
import pytest

from src.decision_engine.rules import (
    evaluate_transaction,
    MONITOR_THRESHOLD,
    REVIEW_THRESHOLD
)


def test_low_risk_transaction():
    result = evaluate_transaction(0.05)

    assert result["risk_tier"] == "Low"
    assert result["action"] == "No model alert"


def test_medium_risk_transaction():
    result = evaluate_transaction(0.30)

    assert result["risk_tier"] == "Medium"
    assert result["action"] == "Monitor transaction"


def test_high_risk_transaction():
    result = evaluate_transaction(0.90)

    assert result["risk_tier"] == "High"
    assert result["action"] == "Flag for analyst review"


def test_exact_review_threshold():
    result = evaluate_transaction(REVIEW_THRESHOLD)

    assert result["risk_tier"] == "High"


def test_exact_monitor_threshold():
    result = evaluate_transaction(MONITOR_THRESHOLD)

    assert result["risk_tier"] == "Medium"


def test_invalid_score_above_one():
    with pytest.raises(ValueError):
        evaluate_transaction(1.5)


def test_invalid_negative_score():
    with pytest.raises(ValueError):
        evaluate_transaction(-0.1)


def test_invalid_threshold_configuration():
    with pytest.raises(ValueError):
        evaluate_transaction(
            0.5,
            monitor_threshold=0.7,
            review_threshold=0.5
        )
