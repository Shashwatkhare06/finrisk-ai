
"""
FinRisk AI - Fraud Decision Engine

Converts model scores into operational review actions.
These are configurable demonstration thresholds.
"""

from typing import Any


# --------------------------------------------------
# CONFIGURABLE THRESHOLDS
# --------------------------------------------------

MONITOR_THRESHOLD = 0.20
REVIEW_THRESHOLD = 0.55003821849823


# --------------------------------------------------
# DECISION FUNCTION
# --------------------------------------------------

def evaluate_transaction(
    model_score: float,
    monitor_threshold: float = MONITOR_THRESHOLD,
    review_threshold: float = REVIEW_THRESHOLD
) -> dict[str, Any]:

    score = float(model_score)

    if not 0 <= score <= 1:
        raise ValueError("Model score must be between 0 and 1.")

    if not 0 <= monitor_threshold < review_threshold <= 1:
        raise ValueError(
            "Thresholds must satisfy: "
            "0 <= monitor_threshold < review_threshold <= 1."
        )

    if score >= review_threshold:
        return {
            "risk_tier": "High",
            "action": "Flag for analyst review",
            "reason": (
                "Model score meets or exceeds the review threshold."
            )
        }

    if score >= monitor_threshold:
        return {
            "risk_tier": "Medium",
            "action": "Monitor transaction",
            "reason": (
                "Model score is above the monitoring threshold "
                "but below the review threshold."
            )
        }

    return {
        "risk_tier": "Low",
        "action": "No model alert",
        "reason": (
            "Model score is below the monitoring threshold."
        )
    }
