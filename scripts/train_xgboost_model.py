from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from food_recommender.pipeline import (  # noqa: E402
    add_baseline_scores,
    evaluate_ranking,
    format_metrics,
    score_xgboost_ranker,
    split_by_session_time,
    train_xgboost_ranker,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and save the XGBoost restaurant ranker.")
    parser.add_argument(
        "--interactions",
        default="data/generated/interactions.csv",
        help="Generated interaction CSV used for training.",
    )
    parser.add_argument("--model-dir", default="models", help="Directory for model artifacts.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Session-level evaluation holdout fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for XGBoost.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    interactions_path = ROOT / args.interactions
    model_dir = ROOT / args.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    interactions = pd.read_csv(interactions_path)
    train, test = split_by_session_time(interactions, test_size=args.test_size)

    eval_model, feature_columns = train_xgboost_ranker(train, random_state=args.seed)
    scored_test = add_baseline_scores(score_xgboost_ranker(eval_model, test))
    metrics = {
        "xgboost_ranker": evaluate_ranking(scored_test, "xgboost_score", k=10),
        "content_baseline": evaluate_ranking(scored_test, "content_score", k=10),
        "popularity_baseline": evaluate_ranking(scored_test, "popularity_score", k=10),
    }

    final_model, feature_columns = train_xgboost_ranker(interactions, random_state=args.seed)
    final_model.save_model(model_dir / "xgboost_ranker.json")
    (model_dir / "feature_columns.json").write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")
    (model_dir / "xgboost_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Saved model artifacts:")
    print(f"- {model_dir / 'xgboost_ranker.json'}")
    print(f"- {model_dir / 'feature_columns.json'}")
    print(f"- {model_dir / 'xgboost_metrics.json'}")
    print()
    print(format_metrics(metrics).to_string())


if __name__ == "__main__":
    main()
