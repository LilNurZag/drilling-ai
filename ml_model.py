from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from data_models import GISMethod, LithologyType, RiskType


class GISRecommender:
    def __init__(self):
        self.model = MultiOutputClassifier(RandomForestClassifier(n_estimators=200, random_state=42))
        self.lithology_encoder = MultiLabelBinarizer(classes=list(LithologyType))
        self.risk_encoder = MultiLabelBinarizer(classes=list(RiskType))
        self.methods_encoder = MultiLabelBinarizer(classes=list(GISMethod))
        self.scaler = StandardScaler()

    def _preprocess_features(self, X: List[Dict[str, Any]]) -> np.ndarray:
        df = pd.DataFrame(X)
        df = df.copy()
        df["thickness"] = (df["bottom_md"] - df["top_md"]).clip(lower=0)

        # Numeric features
        numeric_cols = ["top_md", "bottom_md", "thickness"]

        # Booleans
        df["is_productive"] = df["is_productive"].astype(int)

        # Multi-label categorical
        litho = self.lithology_encoder.transform(df["lithology"]) if hasattr(self.lithology_encoder, "classes_") else self.lithology_encoder.fit_transform(df["lithology"]) 
        risk = self.risk_encoder.transform(df["risks"]) if hasattr(self.risk_encoder, "classes_") else self.risk_encoder.fit_transform(df["risks"]) 

        # Scale numeric
        numeric = df[numeric_cols].values.astype(float)
        if hasattr(self.scaler, "scale_"):
            numeric_scaled = self.scaler.transform(numeric)
        else:
            numeric_scaled = self.scaler.fit_transform(numeric)

        # Concatenate features: numeric + is_productive + litho + risk
        X_processed = np.hstack([
            numeric_scaled,
            df[["is_productive"]].values,
            litho,
            risk,
        ])

        return X_processed

    def fit(self, X_features: List[Dict[str, Any]], y_methods: List[List[GISMethod]]):
        y_encoded = self.methods_encoder.fit_transform(y_methods)
        X_processed = self._preprocess_features(X_features)
        self.model.fit(X_processed, y_encoded)

    def predict_proba(self, X_features: List[Dict[str, Any]]) -> Dict[GISMethod, float]:
        X_processed = self._preprocess_features(X_features)
        probas_list = self.model.predict_proba(X_processed)
        # Aggregate first sample probabilities
        method_probs: Dict[GISMethod, float] = {}
        for idx, method in enumerate(self.methods_encoder.classes_):
            # MultiOutputClassifier returns list of estimators' proba arrays
            proba = probas_list[idx][0, 1] if probas_list[idx].ndim == 2 else float(probas_list[idx][1])
            method_probs[method] = float(proba)
        return method_probs

    def recommend(self, interval_features: Dict[str, Any], cost_weights: Dict[GISMethod, float] | None = None, risk_weights: Dict[GISMethod, float] | None = None, top_k: int = 10):
        probs = self.predict_proba([interval_features])
        scores: List[tuple[GISMethod, float]] = []
        for method, p in probs.items():
            cost_w = (cost_weights or {}).get(method, 1.0)
            risk_w = (risk_weights or {}).get(method, 1.0)
            score = p / (cost_w * risk_w)
            scores.append((method, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def save(self, path: str):
        bundle = {
            "model": self.model,
            "lithology_encoder": self.lithology_encoder,
            "risk_encoder": self.risk_encoder,
            "methods_encoder": self.methods_encoder,
            "scaler": self.scaler,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, path)

    @classmethod
    def load(cls, path: str) -> "GISRecommender":
        bundle = joblib.load(path)
        inst = cls()
        inst.model = bundle["model"]
        inst.lithology_encoder = bundle["lithology_encoder"]
        inst.risk_encoder = bundle["risk_encoder"]
        inst.methods_encoder = bundle["methods_encoder"]
        inst.scaler = bundle["scaler"]
        return inst


def build_training_data(parsed_json_path: str):
    data = json.loads(Path(parsed_json_path).read_text(encoding="utf-8"))
    intervals = data.get("gis_intervals", [])

    X: List[Dict[str, Any]] = []
    y: List[List[GISMethod]] = []
    for it in intervals:
        X.append(
            {
                "top_md": it.get("top_md", 0.0),
                "bottom_md": it.get("bottom_md", 0.0),
                "is_productive": it.get("is_productive", False),
                "lithology": [LithologyType(x) if x in LithologyType.__members__.values() else LithologyType.OTHER for x in it.get("lithology", [])],
                "risks": [RiskType(x) if x in RiskType.__members__.values() else RiskType.NONE for x in it.get("risks", [])],
            }
        )
        methods_raw = it.get("recommended_methods", [])
        methods = []
        for m in methods_raw:
            try:
                methods.append(GISMethod(m))
            except Exception:
                # If already an enum value or unknown, try to map by value
                for enum_item in GISMethod:
                    if enum_item.value == m:
                        methods.append(enum_item)
                        break
        y.append(methods)

    return X, y

