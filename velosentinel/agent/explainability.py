"""
Transaction explainability using optional SHAP and deterministic fallback contributions.
"""
import importlib.util

import pandas as pd

from agent.risk_types import clamp01, safe_float
from agent.scorer import FEATURES, get_model, is_missing_device


class TransactionExplainer:
    def __init__(self, model=None, feature_names=None):
        self.model = model
        self.feature_names = list(feature_names or FEATURES)

    def explain(self, row, background: pd.DataFrame | None = None) -> dict:
        row = dict(row)
        if is_missing_device(row):
            return {
                "method": "rule_fallback",
                "status": "manual_review_required",
                "contributions": [],
                "summary": "device_id missing; automated model explainability skipped",
            }

        model = self._model()
        shap_result = self._try_shap(model, row, background)
        if shap_result is not None:
            return shap_result
        return self._fallback_contributions(model, row)

    def _model(self):
        if self.model is not None:
            return self.model
        try:
            return get_model()
        except FileNotFoundError:
            return None

    def _try_shap(self, model, row, background):
        if model is None or importlib.util.find_spec("shap") is None:
            return None
        try:
            import shap

            background_frame = self._frame(background if background is not None else pd.DataFrame([row]))
            target_frame = self._frame(pd.DataFrame([row]))
            explainer = shap.TreeExplainer(model, data=background_frame)
            shap_values = explainer.shap_values(target_frame)
            if isinstance(shap_values, list):
                values = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
            else:
                values = shap_values[0]
            contributions = self._rank_contributions(values, row)
            return {
                "method": "shap",
                "status": "ok",
                "contributions": contributions,
                "summary": "SHAP feature attribution completed",
            }
        except Exception as exc:
            fallback = self._fallback_contributions(model, row)
            fallback["status"] = "shap_failed"
            fallback["error"] = str(exc)
            return fallback

    def _fallback_contributions(self, model, row) -> dict:
        if model is not None and hasattr(model, "feature_importances_"):
            values = [
                safe_float(row.get(feature)) * safe_float(importance)
                for feature, importance in zip(self.feature_names, model.feature_importances_)
            ]
        else:
            values = [
                self._heuristic_feature_score(feature, row)
                for feature in self.feature_names
            ]

        return {
            "method": "feature_contribution_fallback",
            "status": "ok",
            "contributions": self._rank_contributions(values, row),
            "summary": "Fallback feature contribution ranking completed",
        }

    def _rank_contributions(self, values, row) -> list[dict]:
        contributions = []
        max_abs = max([abs(safe_float(value)) for value in values] + [1.0])
        for feature, value in zip(self.feature_names, values):
            raw_value = safe_float(value)
            contributions.append({
                "feature": feature,
                "value": row.get(feature, 0),
                "contribution": raw_value,
                "normalized_contribution": clamp01(abs(raw_value) / max_abs),
                "direction": "raises_risk" if raw_value >= 0 else "lowers_risk",
            })
        return sorted(
            contributions,
            key=lambda item: item["normalized_contribution"],
            reverse=True,
        )

    def _heuristic_feature_score(self, feature, row):
        value = safe_float(row.get(feature))
        if feature in {"card_velocity_5min", "device_velocity_5min"}:
            return min(value / 10.0, 1.0)
        if feature == "geo_jump_flag":
            return 0.8 if value > 0 else 0.0
        if feature == "amount_zscore":
            return min(abs(value) / 5.0, 1.0)
        if feature == "new_device_for_card":
            return 0.4 if value > 0 else 0.0
        return value

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df.reindex(columns=self.feature_names, fill_value=0)
        return frame.apply(pd.to_numeric, errors="coerce").fillna(0)
