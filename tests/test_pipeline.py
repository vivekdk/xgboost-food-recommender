from pathlib import Path

from food_recommender.pipeline import (
    add_baseline_scores,
    evaluate_ranking,
    generate_interactions,
    generate_menu_items,
    generate_users,
    load_restaurants,
    score_xgboost_ranker,
    split_by_session_time,
)


DATA_PATH = Path(__file__).resolve().parents[1] / "swiggy" / "swiggy.csv"


def test_synthetic_pipeline_smoke():
    restaurants = load_restaurants(DATA_PATH).head(120)
    menu = generate_menu_items(restaurants, random_state=7)
    users = generate_users(restaurants, n_users=20, random_state=7)
    interactions = generate_interactions(
        restaurants,
        menu,
        users,
        sessions_per_user=2,
        candidates_per_session=12,
        random_state=7,
    )

    assert len(menu) >= len(restaurants) * 4
    assert interactions["label"].isin([0, 1, 2]).all()
    assert interactions.groupby("session_id")["label"].max().eq(2).all()
    assert interactions["restaurant_id"].isin(restaurants["restaurant_id"]).all()

    train, test = split_by_session_time(interactions)
    assert set(train["session_id"]).isdisjoint(set(test["session_id"]))

    scored = add_baseline_scores(test)
    metrics = evaluate_ranking(scored, "content_score", k=5)
    assert 0 <= metrics["ndcg@5"] <= 1


def test_xgboost_scoring_preserves_sorted_row_alignment():
    restaurants = load_restaurants(DATA_PATH).head(80)
    menu = generate_menu_items(restaurants, random_state=11)
    users = generate_users(restaurants, n_users=10, random_state=11)
    interactions = generate_interactions(
        restaurants,
        menu,
        users,
        sessions_per_user=2,
        candidates_per_session=10,
        random_state=11,
    ).sample(frac=1, random_state=11)

    class RowNumberModel:
        def predict(self, x):
            return list(range(len(x)))

    scored = score_xgboost_ranker(RowNumberModel(), interactions)

    assert scored["session_id"].is_monotonic_increasing
    assert scored["xgboost_score"].tolist() == list(range(len(scored)))
