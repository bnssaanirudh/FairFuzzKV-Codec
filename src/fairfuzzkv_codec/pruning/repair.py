import dataclasses
from typing import List, Optional
import torch
from fairfuzzkv_codec.unicode_grouping.schema import GroupRecord


@dataclasses.dataclass
class RepairActionLog:
    head_idx: int
    query_idx: int
    group_text: str
    action: str  # "ACCEPTED" or "REJECTED"
    M: float
    p_E_0: float
    p_E_repair: float
    delta: float
    observed_error: float
    slack: float


class RepairLogger:
    def __init__(self):
        self.logs: List[RepairActionLog] = []

    def log_action(self, action: RepairActionLog):
        self.logs.append(action)

    def print_summary(self):
        accepted = sum(1 for log in self.logs if log.action == "ACCEPTED")
        print(f"RepairLogger Summary: {accepted}/{len(self.logs)} actions accepted.")


class RepairLayer:
    """
    Reintroduces groups based on evidence value vs completion cost,
    while enforcing the strict bound: p_E^repair <= p_E^0 + delta
    """

    def __init__(self, delta: float, logger: Optional[RepairLogger] = None):
        self.delta = delta
        self.logger = logger or RepairLogger()

    def repair(
        self,
        base_mask: torch.Tensor,
        groups: List[GroupRecord],
        attention_scores: torch.Tensor,
        value_tensor: torch.Tensor,
        head_idx: int = 0,
        query_idx: int = 0,
    ) -> torch.Tensor:
        """
        base_mask: [seq_len] boolean mask of baseline retention (for a specific head).
        attention_scores: [seq_len] attention mass.
        value_tensor: [seq_len, head_dim] value representations.
        Returns: repaired mask [seq_len].
        """
        repaired_mask = base_mask.clone()

        # p_E is the mass of EVICTED tokens.
        # Wait, if p_E is mass of evicted tokens, repairing a token REDUCES p_E.
        # If p_E^repair <= p_E^0 + delta, this is trivially true if we only add tokens
        # (since p_E goes down).
        # Actually, "p_E^repair <= p_E^0 + delta" might mean if we swap tokens?
        # "enforcing p_E^repair <= p_E^0 + delta" suggests delta might be the allowed budget 
        # to INCREASE the eviction mass (i.e. evicting some baseline tokens to make room for repairs).
        # But if we just ADD tokens, p_E strictly decreases. Let's assume we are swapping
        # to maintain exactly the same number of tokens.
        # Let's evict the lowest-evidence retained groups to pay for the highest-evidence evicted groups.
        
        # M is max L2 norm of evicted values
        # We need to compute M and p_E dynamically.
        
        # 1. Identify retained and evicted groups
        seq_len = base_mask.size(0)
        
        def group_is_retained(g: GroupRecord) -> bool:
            if not g.token_indices:
                return False
            return bool(repaired_mask[g.token_indices[0]].item())

        retained_groups = [g for g in groups if group_is_retained(g)]
        evicted_groups = [g for g in groups if not group_is_retained(g)]

        # Evidence = sum of attention mass
        # Cost = number of tokens
        def group_evidence(g: GroupRecord) -> float:
            return sum(attention_scores[idx].item() for idx in g.token_indices if idx < seq_len)

        def group_cost(g: GroupRecord) -> int:
            return sum(1 for idx in g.token_indices if idx < seq_len)

        # We want to reintroduce evicted groups with high evidence/cost and high fragility.
        # Fragility acts as a multiplier (e.g. up to 2x weight if highly fragile).
        evicted_groups.sort(
            key=lambda g: (group_evidence(g) * (1.0 + getattr(g, 'fragility_score', 0.0))) / max(1, group_cost(g)), 
            reverse=True
        )
        # We can evict retained groups with low evidence/cost and low fragility to pay for them.
        retained_groups.sort(
            key=lambda g: (group_evidence(g) * (1.0 + getattr(g, 'fragility_score', 0.0))) / max(1, group_cost(g)), 
            reverse=False
        )

        p_E_0 = attention_scores[~base_mask].sum().item()
        current_p_E = p_E_0

        for candidate_group in evicted_groups:
            cand_evidence = group_evidence(candidate_group)
            cand_cost = group_cost(candidate_group)

            if cand_evidence <= 0:
                # Zero-attention group, skip
                continue

            # Find something to evict to pay the cost
            # We must free up at least cand_cost tokens.
            freed_cost = 0
            freed_evidence = 0.0
            groups_to_evict = []

            for r_group in retained_groups:
                if freed_cost >= cand_cost:
                    break
                freed_cost += group_cost(r_group)
                freed_evidence += group_evidence(r_group)
                groups_to_evict.append(r_group)

            if freed_cost >= cand_cost:
                # Proposed swap: add candidate_group, remove groups_to_evict
                proposed_p_E = current_p_E - cand_evidence + freed_evidence
                
                # Check bound: p_E^repair <= p_E^0 + delta
                if proposed_p_E <= p_E_0 + self.delta:
                    # Accept!
                    current_p_E = proposed_p_E
                    for t_idx in candidate_group.token_indices:
                        if t_idx < seq_len:
                            repaired_mask[t_idx] = True
                    for r_group in groups_to_evict:
                        for t_idx in r_group.token_indices:
                            if t_idx < seq_len:
                                repaired_mask[t_idx] = False
                            
                    # Remove from retained list to avoid double eviction
                    for r_group in groups_to_evict:
                        retained_groups.remove(r_group)
                    
                    # Compute M over currently evicted values
                    evicted_mask = ~repaired_mask
                    if evicted_mask.any():
                        M = torch.norm(value_tensor[evicted_mask], p=2, dim=-1).max().item()
                    else:
                        M = 0.0

                    self.logger.log_action(
                        RepairActionLog(
                            head_idx=head_idx,
                            query_idx=query_idx,
                            group_text=candidate_group.original_text,
                            action="ACCEPTED",
                            M=M,
                            p_E_0=p_E_0,
                            p_E_repair=current_p_E,
                            delta=self.delta,
                            observed_error=0.0, # Filled in later by evaluator if needed
                            slack=(p_E_0 + self.delta) - current_p_E,
                        )
                    )
                else:
                    self.logger.log_action(
                        RepairActionLog(
                            head_idx=head_idx,
                            query_idx=query_idx,
                            group_text=candidate_group.original_text,
                            action="REJECTED",
                            M=0.0,
                            p_E_0=p_E_0,
                            p_E_repair=proposed_p_E,
                            delta=self.delta,
                            observed_error=0.0,
                            slack=(p_E_0 + self.delta) - proposed_p_E,
                        )
                    )

        return repaired_mask
