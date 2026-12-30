from typing import List, Tuple, Union
from fairfuzzkv_codec.allocation.solvers import CohortOption, ExactAllocator, GreedyAllocator
from fairfuzzkv_codec.allocation.curve_fitting import ExponentialCurveFitter

class Orchestrator:
    """
    Manages budget, minimum service levels, empty cohorts, and metadata overhead.
    """
    def __init__(
        self,
        cohort_counts: List[int],
        cohort_rd_curves: List[Tuple[List[float], List[float]]],
        metadata_overheads: List[List[int]],
        min_bits: float = 2.0
    ):
        self.L = len(cohort_counts)
        self.cohort_counts = cohort_counts
        self.cohort_rd_curves = cohort_rd_curves
        self.metadata_overheads = metadata_overheads
        self.min_bits = min_bits
        
    def _build_options(self) -> List[List[CohortOption]]:
        options = []
        for layer in range(self.L):
            count = self.cohort_counts[layer]
            if count == 0:
                # Empty cohort: costs nothing, 0 distortion
                options.append([CohortOption(bit_level=0.0, cost=0, distortion=0.0)])
                continue
                
            bits, dists = self.cohort_rd_curves[layer]
            overheads = self.metadata_overheads[layer]
            
            fitter = ExponentialCurveFitter(bits, dists)
            
            cohort_opts = []
            for b, o in zip(bits, overheads):
                if b < self.min_bits:
                    continue # Skip options below minimum service level
                    
                cost = int(b * count) + o
                distortion = fitter.predict(b) * count # total distortion for this cohort
                cohort_opts.append(CohortOption(bit_level=b, cost=cost, distortion=distortion))
                
            if not cohort_opts:
                raise ValueError(f"Cohort {layer} has no valid options satisfying min_bits={self.min_bits}.")
                
            # Ensure strictly increasing cost and strictly decreasing distortion
            # We filter out pareto-dominated options
            pareto_opts: List[CohortOption] = []
            cohort_opts.sort(key=lambda x: (x.cost, x.distortion))
            
            for opt in cohort_opts:
                if not pareto_opts:
                    pareto_opts.append(opt)
                else:
                    last_opt = pareto_opts[-1]
                    if opt.cost > last_opt.cost and opt.distortion < last_opt.distortion:
                        pareto_opts.append(opt)
                        
            if not pareto_opts:
                pareto_opts = [cohort_opts[0]] # Fallback
                
            options.append(pareto_opts)
            
        return options

    def allocate(self, budget: int, use_exact: bool = False) -> Tuple[List[CohortOption], float, int]:
        """
        Allocates bits to cohorts.
        """
        cohort_options = self._build_options()
        
        # Check if even the minimum is feasible
        min_cost = sum(opts[0].cost for opts in cohort_options)
        if min_cost > budget:
            raise ValueError(f"Infeasible budget: minimum cost {min_cost} exceeds budget {budget}.")
            
        solver: Union[ExactAllocator, GreedyAllocator]
        if use_exact:
            solver = ExactAllocator(budget, cohort_options)
        else:
            solver = GreedyAllocator(budget, cohort_options)
            
        return solver.solve()
