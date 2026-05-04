"""Synthetic-data food recommender utilities."""

from .pipeline import (
    add_baseline_scores,
    build_feature_matrix,
    evaluate_ranking,
    format_metrics,
    generate_interactions,
    generate_menu_items,
    generate_users,
    load_restaurants,
    sample_recommendations,
    score_xgboost_ranker,
    split_by_session_time,
    train_xgboost_ranker,
)

__all__ = [
    "add_baseline_scores",
    "build_feature_matrix",
    "evaluate_ranking",
    "format_metrics",
    "generate_interactions",
    "generate_menu_items",
    "generate_users",
    "load_restaurants",
    "sample_recommendations",
    "score_xgboost_ranker",
    "split_by_session_time",
    "train_xgboost_ranker",
]
