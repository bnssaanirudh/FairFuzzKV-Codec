import torch
import pytest
from fairfuzzkv_codec.pruning.selectors import TopAttentionMassSelector, GroupAwareSelector, AggregationRule
from fairfuzzkv_codec.pruning.repair import RepairLayer, RepairLogger
from fairfuzzkv_codec.evaluation.bound_validator import BoundValidator
from fairfuzzkv_codec.unicode_grouping.schema import GroupRecord, SurfaceUnitType

def test_concentrated_attention_bound():
    """Test where one token dominates attention (p_E is very low if we keep it, high if we evict it)."""
    seq_len = 10
    head_dim = 64
    
    query = torch.randn(1, head_dim)
    key = torch.randn(seq_len, head_dim)
    value = torch.randn(seq_len, head_dim)
    
    # Make token 5 dominate attention by making its dot product huge
    key[5] = query[0] * 100.0 
    
    mask = torch.ones(seq_len, dtype=torch.bool)
    mask[5] = False # We maliciously evict the most important token!
    
    report = BoundValidator.validate_bound(query, key, value, mask, check_assumptions=True)
    
    # Since we evicted the dominant token, p_E should be near 1.0, so assumptions_hold should be False
    assert report["p_E"] > 0.99
    assert report["assumptions_hold"] is False
    assert "p_E >=" in report["failure_reason"]

def test_large_value_norms_break_bound():
    """Test where large value norms are correctly bounded by M."""
    seq_len = 10
    head_dim = 64
    
    query = torch.randn(1, head_dim)
    key = torch.randn(seq_len, head_dim)
    value = torch.randn(seq_len, head_dim)
    
    # Give token 2 a massive norm
    value[2] = value[2] * 1000.0
    
    mask = torch.ones(seq_len, dtype=torch.bool)
    mask[2] = False # Evict token 2
    
    report = BoundValidator.validate_bound(query, key, value, mask, check_assumptions=True)
    
    assert report["M"] > 100.0
    assert report["slack"] >= 0.0 # Error should still be less than the (now huge) bound
    assert report["assumptions_hold"] is True

def test_zero_attention_groups_never_repaired():
    """Test that zero-attention groups are evicted and not repaired."""
    seq_len = 15
    head_dim = 64
    
    # Attention scores where tokens 0-4 are high, 5-14 are zero
    attention_scores = torch.zeros(seq_len)
    attention_scores[0:5] = 1.0
    
    value = torch.randn(seq_len, head_dim)
    
    group1 = GroupRecord(
        unit_type=SurfaceUnitType.WORD,
        char_span=(0,5), byte_span=(0,5), normalized_span=(0,5),
        original_text="hello", script_profile=[], token_indices=[0, 1, 2, 3, 4]
    )
    group2 = GroupRecord(
        unit_type=SurfaceUnitType.WORD,
        char_span=(6,10), byte_span=(6,10), normalized_span=(6,10),
        original_text="world", script_profile=[], token_indices=[5, 6, 7, 8, 9]
    )
    group3 = GroupRecord(
        unit_type=SurfaceUnitType.WORD,
        char_span=(11,15), byte_span=(11,15), normalized_span=(11,15),
        original_text="pay", script_profile=[], token_indices=[10, 11, 12, 13, 14]
    )
    
    # Base mask keeps group3 (0 attention) and group2 (0 attention). It evicted group1 (high attention).
    base_mask = torch.zeros(seq_len, dtype=torch.bool)
    base_mask[5:15] = True
    
    logger = RepairLogger()
    repair_layer = RepairLayer(delta=0.5, logger=logger)
    
    repaired_mask = repair_layer.repair(
        base_mask=base_mask,
        groups=[group1, group2, group3],
        attention_scores=attention_scores,
        value_tensor=value
    )
    
    # group1 has high attention, it should be repaired
    assert repaired_mask[0:5].all()
    # group2 has 0 attention, but was in base_mask, however it might be evicted to pay for group1.
    # We just need to check if group1 was accepted
    accepted_logs = [log for log in logger.logs if log.action == "ACCEPTED"]
    assert len(accepted_logs) == 1
    assert accepted_logs[0].group_text == "hello"
    assert accepted_logs[0].group_text == "hello"

def test_duplicated_subtokens_group_aware():
    """Test GroupAwareSelector with duplicated subtokens behaves coherently."""
    seq_len = 4
    # tokens: "a", "a", "a", "b"
    # Say they form two groups: [0, 1, 2] and [3]
    attention_scores = torch.tensor([[[0.1, 0.4, 0.1, 0.9]]]) # [1, 1, seq_len] (batch, heads, seq_len)
    
    group1 = GroupRecord(
        unit_type=SurfaceUnitType.WORD,
        char_span=(0,3), byte_span=(0,3), normalized_span=(0,3),
        original_text="aaa", script_profile=[], token_indices=[0, 1, 2]
    )
    group2 = GroupRecord(
        unit_type=SurfaceUnitType.WORD,
        char_span=(3,4), byte_span=(3,4), normalized_span=(3,4),
        original_text="b", script_profile=[], token_indices=[3]
    )
    
    # Base tensor (dummy, we only use attention scores here)
    tensor = torch.zeros((1, 1, 1, seq_len, 64))
    
    def mock_score_func(t, attn): return attn
    
    # retention_ratio = 0.5 -> k_target = 2
    selector = GroupAwareSelector(base_score_func=mock_score_func, groups=[group1, group2], rule=AggregationRule.MAX)
    mask = selector.compute_mask(tensor, retention_ratio=0.5, attention_scores=attention_scores)
    
    # Since rule=MAX, group1 score = max(0.1, 0.4, 0.1) = 0.4
    # group2 score = 0.9
    # group2 is best. It has 1 token. We need 2 tokens total.
    # So both groups must be selected to meet k_target=2 (which will select 4 tokens).
    assert mask.all()
    
    # Test with rule=SUM, retention=0.25 (k=1)
    # group1 sum = 0.6, group2 sum = 0.9
    # group2 best, gives 1 token, reaches k_target=1.
    selector_sum = GroupAwareSelector(base_score_func=mock_score_func, groups=[group1, group2], rule=AggregationRule.SUM)
    mask_sum = selector_sum.compute_mask(tensor, retention_ratio=0.25, attention_scores=attention_scores)
    
    assert mask_sum[0, 0, 3, 0].item() is True
    assert mask_sum[0, 0, 0, 0].item() is False
