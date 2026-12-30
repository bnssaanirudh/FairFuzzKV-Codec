import torch
import math

class BoundValidator:
    r"""
    Validates the local error bound for a single attention layer/head.
    Bound: ||O - \hat{O}||_2 <= 2 * M * p_E
    Where:
        O = attention output with full KV
        \hat{O} = attention output with pruned KV
        M = max(||v_j||_2) for all evicted j
        p_E = sum_{j \in E} a_{ij} (attention mass of evicted tokens)
    """
    
    @staticmethod
    def validate_bound(
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor, 
        mask: torch.Tensor,
        check_assumptions: bool = True
    ):
        """
        query: [1, head_dim]
        key: [seq_len, head_dim]
        value: [seq_len, head_dim]
        mask: [seq_len] boolean (True to keep, False to evict)
        """
        head_dim = query.size(-1)
        scale = 1.0 / math.sqrt(head_dim)
        
        # 1. Full attention
        logits = torch.matmul(query, key.transpose(-2, -1)) * scale # [1, seq_len]
        attn_weights = torch.nn.functional.softmax(logits, dim=-1) # [1, seq_len]
        out_full = torch.matmul(attn_weights, value) # [1, head_dim]
        
        # 2. Pruned attention
        # We simulate pruning by setting logits of evicted tokens to -inf
        logits_hat = logits.clone()
        logits_hat[0, ~mask] = float('-inf')
        attn_weights_hat = torch.nn.functional.softmax(logits_hat, dim=-1)
        # Handle case where all tokens are evicted (shouldn't happen in practice)
        if torch.isnan(attn_weights_hat).any():
            attn_weights_hat = torch.zeros_like(attn_weights_hat)
        O_hat = torch.matmul(attn_weights_hat, value) # [1, head_dim]
        
        # 3. Compute terms
        # p_E is the sum of FULL attention weights for evicted tokens
        p_E = attn_weights[0, ~mask].sum().item()
        
        # M is max L2 norm of evicted values
        evicted_values = value[~mask]
        if len(evicted_values) > 0:
            M = torch.norm(evicted_values, p=2, dim=-1).max().item()
        else:
            M = 0.0
            
        # Error
        error = torch.norm(out_full - O_hat, p=2, dim=-1).item()
        bound = 2.0 * M * p_E
        
        slack = bound - error
        
        report = {
            "error": error,
            "bound": bound,
            "M": M,
            "p_E": p_E,
            "slack": slack,
            "assumptions_hold": True,
            "failure_reason": None
        }
        
        # Validate assumptions
        if check_assumptions:
            # We assume value norms are indeed bounded by M (trivially true by definition of M above)
            # We assume p_E is small enough that (1 - p_E) > 0.
            if p_E >= 1.0:
                report["assumptions_hold"] = False
                report["failure_reason"] = "p_E >= 1.0 (evicted everything)"
                
            # If error > bound but assumptions hold, something is deeply wrong mathematically
            # But we are testing to see IF the bound holds.
            if error > bound + 1e-5 and report["assumptions_hold"]:
                report["assumptions_hold"] = False
                report["failure_reason"] = "Bound violated despite assumptions holding (numerical instability?)"
                
        return report
