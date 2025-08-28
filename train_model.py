from __future__ import annotations

import argparse
from pathlib import Path

from ml_model import GISRecommender, build_training_data


def main():
    ap = argparse.ArgumentParser(description="Train GIS recommender model")
    ap.add_argument("--data", default="data/parsed_intervals.json", help="Path to parsed JSON data")
    ap.add_argument("--out", default="models/recommender.joblib", help="Output model path")
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Parsed data not found: {data_path}. Run parse_data.py first.")

    X, y = build_training_data(str(data_path))
    if len(X) == 0:
        raise RuntimeError("No intervals found in dataset. Ensure PDF parsing succeeded.")

    recommender = GISRecommender()
    recommender.fit(X, y)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recommender.save(str(out_path))
    print(f"Model trained and saved to {out_path}")


if __name__ == "__main__":
    main()

