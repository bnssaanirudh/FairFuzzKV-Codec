from typing import Dict, List, Tuple
from dataclasses import dataclass

@dataclass
class CohortOption:
    bit_level: float
    cost: int
    distortion: float

class ExactAllocator:
    """
    Dynamic Programming exact solver for the Multiple-Choice Knapsack Problem.
    Used as a baseline for small instances.
    Minimizes total distortion subject to total_cost <= budget.
    """
    def __init__(self, budget: int, cohort_options: List[List[CohortOption]]):
        self.budget = budget
        # Filter out options that exceed budget even for a single cohort (optional optimization)
        self.cohort_options = [
            sorted(opts, key=lambda x: x.cost) 
            for opts in cohort_options
        ]
        
    def solve(self) -> Tuple[List[CohortOption], float, int]:
        L = len(self.cohort_options)
        if L == 0:
            return [], 0.0, 0
            
        # DP table: dp[cost] = min_distortion
        # Initialize with infinity
        dp: Dict[int, Tuple[float, List[CohortOption]]] = {0: (0.0, [])} # cost -> (distortion, [chosen_options])
        
        for layer in range(L):
            next_dp: Dict[int, Tuple[float, List[CohortOption]]] = {}
            for opt in self.cohort_options[layer]:
                for current_cost, (current_dist, choices) in dp.items():
                    new_cost = current_cost + opt.cost
                    if new_cost <= self.budget:
                        new_dist = current_dist + opt.distortion
                        if new_cost not in next_dp or new_dist < next_dp[new_cost][0]:
                            next_dp[new_cost] = (new_dist, choices + [opt])
            dp = next_dp
            
        if not dp:
            # Infeasible budget
            raise ValueError("Infeasible budget: Cannot satisfy even the minimum allocations.")
            
        # Find the minimum distortion among all valid costs
        best_cost = min(dp.keys(), key=lambda c: dp[c][0])
        best_dist, best_choices = dp[best_cost]
        
        return best_choices, best_dist, best_cost


class GreedyAllocator:
    """
    Scalable marginal utility (water-filling) solver.
    O(L * K * log(L)) where K is max bit levels.
    """
    def __init__(self, budget: int, cohort_options: List[List[CohortOption]]):
        self.budget = budget
        # Sort options by cost ascending for each cohort
        self.cohort_options = [
            sorted(opts, key=lambda x: x.cost) 
            for opts in cohort_options
        ]
        
    def solve(self) -> Tuple[List[CohortOption], float, int]:
        L = len(self.cohort_options)
        if L == 0:
            return [], 0.0, 0
            
        current_choices = [0] * L
        current_cost = sum(self.cohort_options[layer][0].cost for layer in range(L))
        
        if current_cost > self.budget:
            raise ValueError("Infeasible budget: Cannot satisfy even the minimum allocations.")
            
        # Greedily upgrade
        while True:
            best_l = -1
            best_marginal_utility = -1.0
            
            for layer in range(L):
                idx = current_choices[layer]
                if idx + 1 < len(self.cohort_options[layer]):
                    opt_curr = self.cohort_options[layer][idx]
                    opt_next = self.cohort_options[layer][idx + 1]
                    
                    cost_diff = opt_next.cost - opt_curr.cost
                    if cost_diff <= 0:
                        # Should not happen if strictly increasing, but handle to avoid div by zero
                        continue
                        
                    if current_cost + cost_diff <= self.budget:
                        dist_diff = opt_curr.distortion - opt_next.distortion
                        marginal_utility = dist_diff / cost_diff
                        
                        if marginal_utility > best_marginal_utility:
                            best_marginal_utility = marginal_utility
                            best_l = layer
                            
            if best_l == -1:
                break # No more valid upgrades
                
            # Apply upgrade
            opt_curr = self.cohort_options[best_l][current_choices[best_l]]
            opt_next = self.cohort_options[best_l][current_choices[best_l] + 1]
            current_cost += (opt_next.cost - opt_curr.cost)
            current_choices[best_l] += 1
            
        final_choices = [self.cohort_options[layer][current_choices[layer]] for layer in range(L)]
        final_dist = sum(opt.distortion for opt in final_choices)
        
        return final_choices, final_dist, current_cost
