from typing import Protocol, List, Optional, Callable, Dict, Tuple
import torch
from enum import Enum
from fairfuzzkv_codec.unicode_grouping.schema import GroupRecord

class AggregationRule(str, Enum):
    MAX = "max"
    SUM = "sum"
    MEAN = "mean"

class BaselineSelector(Protocol):
    """Protocol for token selection independent of quantization constraints."""
    
    def compute_mask(
        self, 
        tensor: torch.Tensor, 
        retention_ratio: float, 
        attention_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Computes a boolean mask indicating which tokens to retain.
        tensor shape: [layers, batch, heads, seq_len, head_dim]
        returns mask: [layers, batch, heads, seq_len, 1]
        """
        ...

class RecencySelector:
    """Retains the most recent (trailing) k tokens."""
    def compute_mask(
        self, 
        tensor: torch.Tensor, 
        retention_ratio: float, 
        attention_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        seq_len = tensor.size(3)
        k = max(1, int(seq_len * retention_ratio))
        
        mask = torch.zeros_like(tensor[..., 0], dtype=torch.bool)
        if k > 0:
            mask[..., -k:] = True
            
        return mask.unsqueeze(-1)


class TopKScoreSelector:
    """Retains top k tokens based on an external scoring function (e.g. L2 norm)."""
    def __init__(self, score_func: Callable[[torch.Tensor], torch.Tensor]):
        """
        score_func: maps tensor [..., seq_len, head_dim] to [..., seq_len]
        """
        self.score_func = score_func
        
    def compute_mask(
        self, 
        tensor: torch.Tensor, 
        retention_ratio: float, 
        attention_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        seq_len = tensor.size(3)
        k = max(1, int(seq_len * retention_ratio))
        
        scores = self.score_func(tensor)
        _, topk_indices = torch.topk(scores, k, dim=3)
        
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(3, topk_indices, True)
        
        return mask.unsqueeze(-1)


class TopAttentionMassSelector:
    """Retains tokens that have the highest attention mass."""
    def compute_mask(
        self, 
        tensor: torch.Tensor, 
        retention_ratio: float, 
        attention_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if attention_scores is None:
            raise ValueError("TopAttentionMassSelector requires attention_scores.")
            
        seq_len = tensor.size(3)
        k = max(1, int(seq_len * retention_ratio))
        
        if attention_scores.dim() == 3:
            attention_scores = attention_scores.unsqueeze(0).expand(tensor.size(0), -1, -1, -1)
            
        _, topk_indices = torch.topk(attention_scores, k, dim=3)
        
        mask = torch.zeros_like(attention_scores, dtype=torch.bool)
        mask.scatter_(3, topk_indices, True)
        
        return mask.unsqueeze(-1)


class GroupAwareSelector:
    """
    Wraps another selector score function. Aggregates scores for tokens belonging to the same GroupRecord.
    If a group is retained, ALL its tokens are retained. If evicted, ALL are evicted.
    """
    def __init__(
        self, 
        base_score_func: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
        groups: List[GroupRecord], 
        rule: AggregationRule = AggregationRule.MAX
    ):
        self.base_score_func = base_score_func
        self.groups = groups
        self.rule = rule

    def compute_mask(
        self, 
        tensor: torch.Tensor, 
        retention_ratio: float, 
        attention_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        seq_len = tensor.size(3)
        k_target = max(1, int(seq_len * retention_ratio))
        
        raw_scores = self.base_score_func(tensor, attention_scores)
        
        num_groups = len(self.groups)
        if num_groups == 0:
            _, topk_indices = torch.topk(raw_scores, k_target, dim=3)
            mask = torch.zeros_like(raw_scores, dtype=torch.bool)
            mask.scatter_(3, topk_indices, True)
            return mask.unsqueeze(-1)

        M = torch.zeros((num_groups, seq_len), dtype=torch.float32, device=tensor.device)
        for g_idx, g in enumerate(self.groups):
            for t_idx in g.token_indices:
                if t_idx < seq_len:
                    M[g_idx, t_idx] = 1.0

        if self.rule == AggregationRule.SUM:
            group_scores = torch.einsum('...s, gs -> ...g', raw_scores, M)
        elif self.rule == AggregationRule.MEAN:
            counts = M.sum(dim=1).clamp(min=1)
            group_scores = torch.einsum('...s, gs -> ...g', raw_scores, M) / counts
        elif self.rule == AggregationRule.MAX:
            M_bool = M.bool()
            group_scores = torch.zeros((*raw_scores.shape[:-1], num_groups), device=tensor.device)
            for g_idx in range(num_groups):
                mask_g = M_bool[g_idx]
                if mask_g.any():
                    group_scores[..., g_idx] = raw_scores[..., mask_g].max(dim=-1).values
                else:
                    group_scores[..., g_idx] = -float('inf')
        
        sorted_indices = torch.argsort(group_scores, dim=-1, descending=True)
        tokens_per_group = M.sum(dim=-1)
        
        gathered_counts = tokens_per_group[sorted_indices]
        cum_counts = torch.cumsum(gathered_counts, dim=-1)
        
        prev_cum_counts = torch.cat([torch.zeros_like(cum_counts[..., :1]), cum_counts[..., :-1]], dim=-1)
        group_mask_sorted = prev_cum_counts < k_target
        
        if k_target > 0:
            group_mask_sorted[..., 0] = True 
            
        group_mask = torch.zeros_like(group_mask_sorted)
        group_mask.scatter_(-1, sorted_indices, group_mask_sorted)
        
        mask = torch.einsum('...g, gs -> ...s', group_mask.float(), M) > 0.5
        
        return mask.unsqueeze(-1)
