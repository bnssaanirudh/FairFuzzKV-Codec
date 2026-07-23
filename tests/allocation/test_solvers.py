import pytest
from fairfuzzkv_codec.allocation.solvers import CohortOption, ExactAllocator, GreedyAllocator

def generate_random_instance(L=5, max_options=4):
    import random
    cohort_options = []
    for _ in range(L):
        opts = []
        cost = 0
        dist = 100.0
        for b in range(max_options):
            cost += random.randint(10, 50)
            dist *= random.uniform(0.5, 0.9)
            opts.append(CohortOption(bit_level=float(b+1), cost=cost, distortion=dist))
        cohort_options.append(opts)
    return cohort_options

def test_exact_vs_greedy_optimality_gap():
    # Test on a small instance to compare exact vs greedy
    cohort_options = generate_random_instance(L=3, max_options=3)
    
    # Min cost is sum of first options
    min_cost = sum(opts[0].cost for opts in cohort_options)
    budget = min_cost + 100 
    
    exact = ExactAllocator(budget, cohort_options)
    _, exact_dist, exact_cost = exact.solve()
    
    greedy = GreedyAllocator(budget, cohort_options)
    _, greedy_dist, greedy_cost = greedy.solve()
    
    # Exact should have distortion <= greedy
    # Sometimes they might be identical
    assert exact_dist <= greedy_dist + 1e-5
    assert exact_cost <= budget
    assert greedy_cost <= budget
    
    # Log optimality gap (for reporting)
    gap = (greedy_dist - exact_dist) / exact_dist if exact_dist > 0 else 0
    print(f"Optimality Gap: {gap:.2%}")
    assert gap < 0.5 # Greedy shouldn't be insanely worse on a well-behaved monotonic convex curve

def test_infeasible_budget():
    cohort_options = [
        [CohortOption(bit_level=2.0, cost=100, distortion=10.0)]
    ]
    budget = 50 # Less than minimum cost
    
    with pytest.raises(ValueError, match="Infeasible budget"):
        exact = ExactAllocator(budget, cohort_options)
        exact.solve()
        
    with pytest.raises(ValueError, match="Infeasible budget"):
        greedy = GreedyAllocator(budget, cohort_options)
        greedy.solve()
