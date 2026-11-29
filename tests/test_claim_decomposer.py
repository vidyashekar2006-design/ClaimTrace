from src.claim_decomposer import decompose_claim


def test_compound_claim_splits_predicate_clauses():
    result = decompose_claim("The company was founded in 2010 and it launched its first product in 2012")
    assert result["is_compound"] is True
    assert len(result["subclaims"]) == 2


def test_simple_claim_stays_intact():
    result = decompose_claim("The Eiffel Tower is located in Paris, France")
    assert result["is_compound"] is False
    assert result["subclaims"][0]["text"] == "The Eiffel Tower is located in Paris, France"


def test_coordinated_subject_is_not_split():
    result = decompose_claim("Alice and Bob are researchers")
    assert result["is_compound"] is False
    assert len(result["subclaims"]) == 1


def test_empty_claim_returns_no_subclaims():
    result = decompose_claim(" ")
    assert result["subclaims"] == []
