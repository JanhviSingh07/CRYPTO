"""Explain recorded XGBoost alerts with the model's native TreeSHAP values."""

from xgboost import DMatrix


def explain_alerts(model, features, limit=5):
    """Return the largest absolute contributions for each alert row."""
    best_iteration = getattr(model, "best_iteration", None)
    iteration_range = (0, best_iteration + 1) if best_iteration is not None else (0, 0)
    margins = model.get_booster().predict(
        DMatrix(features), pred_contribs=True, iteration_range=iteration_range
    )
    explanations = []
    for values, contributions in zip(features.itertuples(index=False, name=None), margins):
        ranked = sorted(
            zip(features.columns, values, contributions[:-1]),
            key=lambda item: abs(item[2]),
            reverse=True,
        )
        explanations.append({
            "base_margin": float(contributions[-1]),
            "remaining_margin": float(sum(item[2] for item in ranked[limit:])),
            "top_features": [
                {"name": name, "value": float(value), "contribution": float(contribution)}
                for name, value, contribution in ranked[:limit]
            ],
        })
    return explanations
