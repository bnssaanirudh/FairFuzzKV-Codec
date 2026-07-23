import pytest
from fairfuzzkv_codec.allocation.orchestrator import Orchestrator

def test_orchestrator_empty_cohorts():
    cohort_counts = [1000, 0, 500]
    # D(b) = 100 * exp(-0.5 * b)
    import numpy as np
    bits = [2.0, 4.0, 8.0]
    dists = [100 * np.exp(-0.5 * b) for b in bits]
    
    cohort_rd_curves = [
        (bits, dists),
        ([], []), # Empty
        (bits, dists)
    ]
    
    metadata_overheads = [
        [10, 10, 10],
        [],
        [10, 10, 10]
    ]
    
    orchestrator = Orchestrator(cohort_counts, cohort_rd_curves, metadata_overheads, min_bits=2.0)
    opts = orchestrator._build_options()
    
    assert len(opts) == 3
    # Empty cohort has 1 option: cost=0, dist=0
    assert len(opts[1]) == 1
    assert opts[1][0].cost == 0
    assert opts[1][0].distortion == 0.0
    
    # Solve
    budget = 10000
    choices, final_dist, final_cost = orchestrator.allocate(budget, use_exact=False)
    
    assert len(choices) == 3
    assert choices[1].cost == 0

def test_orchestrator_infeasible():
    cohort_counts = [1000]
    bits = [2.0, 4.0, 8.0]
    dists = [50.0, 20.0, 5.0]
    metadata_overheads = [[0, 0, 0]]
    
    orchestrator = Orchestrator(cohort_counts, [(bits, dists)], metadata_overheads, min_bits=2.0)
    
    with pytest.raises(ValueError, match="Infeasible budget"):
        orchestrator.allocate(1000, use_exact=False) # Min cost is 1000 * 2.0 = 2000
