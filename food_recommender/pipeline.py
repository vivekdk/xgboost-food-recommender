from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DISH_LIBRARY: dict[str, list[str]] = {
    "andhra": ["Andhra Chicken Curry", "Gongura Rice", "Pesarattu", "Kodi Pulao"],
    "bakery": ["Veg Puff", "Chocolate Pastry", "Paneer Bun", "Fruit Cake"],
    "bengali": ["Kosha Mangsho", "Aloo Posto", "Luchi", "Mishti Doi"],
    "beverages": ["Cold Coffee", "Masala Chai", "Fresh Lime Soda", "Mango Lassi"],
    "biryani": ["Hyderabadi Biryani", "Chicken Dum Biryani", "Veg Biryani", "Egg Biryani"],
    "burger": ["Crispy Veg Burger", "Chicken Burger", "Cheese Burger", "Peri Peri Burger"],
    "cafe": ["Cold Coffee", "Club Sandwich", "Garlic Bread", "Cafe Mocha"],
    "chinese": ["Veg Hakka Noodles", "Chilli Chicken", "Fried Rice", "Manchurian Gravy"],
    "continental": ["Grilled Sandwich", "Pasta Alfredo", "Herb Rice Bowl", "Chicken Steak"],
    "desserts": ["Gulab Jamun", "Chocolate Brownie", "Rasmalai", "Ice Cream Sundae"],
    "fast food": ["French Fries", "Cheese Sandwich", "Veg Wrap", "Loaded Nachos"],
    "healthy food": ["Quinoa Bowl", "Greek Salad", "Sprouts Chaat", "Grilled Paneer Bowl"],
    "italian": ["Margherita Pizza", "Penne Arrabbiata", "Lasagna", "Garlic Bread"],
    "kerala": ["Appam With Stew", "Malabar Parotta", "Kerala Fish Curry", "Puttu Kadala"],
    "lucknowi": ["Galouti Kebab", "Awadhi Biryani", "Sheermal", "Nihari"],
    "maharashtrian": ["Vada Pav", "Misal Pav", "Pav Bhaji", "Sabudana Khichdi"],
    "mughlai": ["Chicken Korma", "Mutton Seekh Kebab", "Shahi Paneer", "Roomali Roti"],
    "north indian": ["Paneer Butter Masala", "Dal Makhani", "Chole Bhature", "Butter Naan"],
    "pizza": ["Margherita Pizza", "Farmhouse Pizza", "Chicken Tikka Pizza", "Cheese Burst Pizza"],
    "punjabi": ["Sarson Ka Saag", "Amritsari Kulcha", "Rajma Chawal", "Lassi"],
    "rolls": ["Paneer Kathi Roll", "Chicken Roll", "Egg Roll", "Aloo Roll"],
    "seafood": ["Fish Curry", "Prawn Masala", "Tandoori Fish", "Crab Pepper Fry"],
    "south indian": ["Masala Dosa", "Idli Sambar", "Medu Vada", "Curd Rice"],
    "street food": ["Pani Puri", "Dahi Puri", "Samosa Chaat", "Aloo Tikki"],
    "tandoor": ["Tandoori Chicken", "Paneer Tikka", "Tandoori Roti", "Malai Chaap"],
}

DEFAULT_DISHES = ["Chef Special Thali", "Signature Rice Bowl", "House Special Curry", "Classic Combo"]
VEG_KEYWORDS = ("veg", "paneer", "dal", "idli", "dosa", "aloo", "chole", "rajma", "salad", "lassi")
NON_VEG_KEYWORDS = ("chicken", "mutton", "fish", "prawn", "crab", "egg", "kebab", "steak")


@dataclass(frozen=True)
class RankingData:
    """Feature matrix components expected by XGBoost's ranking API."""

    frame: pd.DataFrame
    x: pd.DataFrame
    y: pd.Series
    groups: list[int]
    feature_columns: list[str]


def _clean_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return re.sub(r"\s+", " ", text.strip().lower())


def _split_cuisines(value: object) -> list[str]:
    cuisines = [_clean_text(part) for part in str(value).split(",")]
    return [cuisine for cuisine in cuisines if cuisine]


def _price_band(price: float) -> str:
    if price <= 250:
        return "budget"
    if price <= 500:
        return "mid"
    return "premium"


def _safe_minmax(series: pd.Series) -> pd.Series:
    low = series.min()
    high = series.max()
    if math.isclose(float(low), float(high)):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - low) / (high - low)


def _softmax_sample(values: np.ndarray, rng: np.random.Generator) -> int:
    shifted = values - values.max()
    weights = np.exp(shifted)
    probs = weights / weights.sum()
    return int(rng.choice(np.arange(len(values)), p=probs))


def load_restaurants(path: str | Path) -> pd.DataFrame:
    """Load and normalize the Swiggy restaurant CSV."""

    restaurants = pd.read_csv(path).rename(
        columns={
            "ID": "restaurant_id",
            "Area": "area",
            "City": "city",
            "Restaurant": "restaurant_name",
            "Price": "price",
            "Avg ratings": "avg_rating",
            "Total ratings": "total_ratings",
            "Food type": "food_type",
            "Address": "address",
            "Delivery time": "delivery_time",
        }
    )
    restaurants["restaurant_id"] = restaurants["restaurant_id"].astype(str)
    for column in ["area", "city", "restaurant_name", "food_type", "address"]:
        restaurants[column] = restaurants[column].fillna("").astype(str).str.strip()
    restaurants["cuisine_list"] = restaurants["food_type"].apply(_split_cuisines)
    restaurants["primary_cuisine"] = restaurants["cuisine_list"].apply(lambda items: items[0] if items else "general")
    restaurants["price_band"] = restaurants["price"].fillna(restaurants["price"].median()).apply(_price_band)
    restaurants["rating_norm"] = _safe_minmax(restaurants["avg_rating"].fillna(restaurants["avg_rating"].median()))
    restaurants["popularity_norm"] = _safe_minmax(np.log1p(restaurants["total_ratings"].fillna(0)))
    restaurants["delivery_norm"] = _safe_minmax(restaurants["delivery_time"].fillna(restaurants["delivery_time"].median()))
    return restaurants


def generate_menu_items(
    restaurants: pd.DataFrame,
    min_items: int = 4,
    max_items: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create plausible synthetic menu items from restaurant cuisines and price bands."""

    rng = np.random.default_rng(random_state)
    rows: list[dict[str, object]] = []
    spice_levels = ["mild", "medium", "hot"]

    for _, restaurant in restaurants.iterrows():
        cuisines = restaurant["cuisine_list"] or [restaurant["primary_cuisine"]]
        candidate_dishes: list[tuple[str, str]] = []
        for cuisine in cuisines:
            dishes = DISH_LIBRARY.get(cuisine, DEFAULT_DISHES)
            sampled = rng.choice(dishes, size=min(2, len(dishes)), replace=False)
            candidate_dishes.extend((cuisine, dish) for dish in sampled)

        rng.shuffle(candidate_dishes)
        target_count = int(rng.integers(min_items, max_items + 1))
        while len(candidate_dishes) < target_count:
            cuisine = str(rng.choice(cuisines))
            dish = str(rng.choice(DISH_LIBRARY.get(cuisine, DEFAULT_DISHES)))
            candidate_dishes.append((cuisine, dish))

        seen_names: set[str] = set()
        for position, (cuisine, dish) in enumerate(candidate_dishes[:target_count], start=1):
            item_name = dish
            if item_name in seen_names:
                item_name = f"{dish} {position}"
            seen_names.add(item_name)

            base_price = float(restaurant["price"])
            item_price = round(max(49, rng.normal(base_price * 0.42, base_price * 0.08)) / 10) * 10
            lowered = item_name.lower()
            is_non_veg = any(keyword in lowered for keyword in NON_VEG_KEYWORDS)
            is_veg = not is_non_veg or any(keyword in lowered for keyword in VEG_KEYWORDS)

            rows.append(
                {
                    "menu_item_id": f"M{restaurant['restaurant_id']}_{position}",
                    "restaurant_id": restaurant["restaurant_id"],
                    "item_name": item_name,
                    "cuisine": cuisine,
                    "category": "main" if position <= max(2, target_count - 2) else "side",
                    "veg_flag": bool(is_veg),
                    "item_price": float(item_price),
                    "spice_level": str(rng.choice(spice_levels, p=[0.25, 0.55, 0.20])),
                }
            )

    return pd.DataFrame(rows)


def generate_users(restaurants: pd.DataFrame, n_users: int = 800, random_state: int = 42) -> pd.DataFrame:
    """Create synthetic user personas with location and preference attributes."""

    rng = np.random.default_rng(random_state)
    city_counts = restaurants["city"].value_counts(normalize=True)
    cuisine_counts = restaurants["primary_cuisine"].value_counts(normalize=True)
    rows: list[dict[str, object]] = []

    for user_idx in range(n_users):
        city = str(rng.choice(city_counts.index.to_numpy(), p=city_counts.to_numpy()))
        city_areas = restaurants.loc[restaurants["city"] == city, "area"].dropna()
        area = str(rng.choice(city_areas.to_numpy())) if len(city_areas) else ""
        n_preferences = int(rng.integers(2, 5))
        preferred_cuisines = rng.choice(
            cuisine_counts.index.to_numpy(),
            size=min(n_preferences, len(cuisine_counts)),
            replace=False,
            p=cuisine_counts.to_numpy(),
        ).tolist()
        rows.append(
            {
                "user_id": f"U{user_idx:04d}",
                "home_city": city,
                "home_area": area,
                "preferred_cuisines": preferred_cuisines,
                "price_preference": str(rng.choice(["budget", "mid", "premium"], p=[0.45, 0.40, 0.15])),
                "rating_sensitivity": float(rng.uniform(0.5, 1.8)),
                "popularity_sensitivity": float(rng.uniform(0.2, 1.4)),
                "delivery_sensitivity": float(rng.uniform(0.4, 1.8)),
                "locality_bias": float(rng.uniform(0.4, 1.8)),
                "veg_preference": bool(rng.choice([True, False], p=[0.62, 0.38])),
            }
        )

    return pd.DataFrame(rows)


def generate_interactions(
    restaurants: pd.DataFrame,
    menu_items: pd.DataFrame,
    users: pd.DataFrame,
    sessions_per_user: int = 8,
    candidates_per_session: int = 30,
    clicks_per_session: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Simulate search sessions with impression, click, and order labels."""

    rng = np.random.default_rng(random_state)
    all_cuisines = sorted({cuisine for cuisines in restaurants["cuisine_list"] for cuisine in cuisines})
    default_menu_by_restaurant: dict[str, dict[str, object]] = {}
    cuisine_menu_by_restaurant: dict[tuple[str, str], dict[str, object]] = {}
    for restaurant_id, group in menu_items.groupby("restaurant_id"):
        records = group.to_dict("records")
        default_menu_by_restaurant[restaurant_id] = records[0]
        for item in records:
            cuisine_menu_by_restaurant.setdefault((restaurant_id, str(item["cuisine"])), item)

    rows: list[dict[str, object]] = []
    session_idx = 0
    base_timestamp = pd.Timestamp("2025-01-01")

    for _, user in users.iterrows():
        preferred_cuisines = list(user["preferred_cuisines"])
        for _ in range(sessions_per_user):
            session_id = f"S{session_idx:06d}"
            session_idx += 1
            query_cuisine = str(
                rng.choice(preferred_cuisines if rng.random() < 0.75 else all_cuisines)
            )
            city = str(user["home_city"] if rng.random() < 0.92 else rng.choice(restaurants["city"].unique()))
            area = str(user["home_area"])

            city_pool = restaurants.loc[restaurants["city"] == city]
            candidate_pool = city_pool if len(city_pool) >= candidates_per_session else restaurants
            replace = len(candidate_pool) < candidates_per_session
            candidates = candidate_pool.sample(
                n=candidates_per_session,
                replace=replace,
                random_state=int(rng.integers(0, 1_000_000)),
            ).reset_index(drop=True)

            utilities: list[float] = []
            feature_rows: list[dict[str, object]] = []
            for restaurant in candidates.to_dict("records"):
                cuisines = set(restaurant["cuisine_list"])
                cuisine_match = float(query_cuisine in cuisines or query_cuisine == restaurant["primary_cuisine"])
                city_match = float(restaurant["city"] == city)
                area_match = float(str(restaurant["area"]) == area)
                price_fit = float(restaurant["price_band"] == user["price_preference"])
                delivery_fit = 1.0 - float(restaurant["delivery_norm"])
                preference_match = float(len(cuisines.intersection(preferred_cuisines)) > 0)

                utility = (
                    2.2 * cuisine_match
                    + 1.2 * preference_match
                    + float(user["locality_bias"]) * area_match
                    + 0.7 * city_match
                    + 0.9 * price_fit
                    + float(user["rating_sensitivity"]) * float(restaurant["rating_norm"])
                    + float(user["popularity_sensitivity"]) * float(restaurant["popularity_norm"])
                    + float(user["delivery_sensitivity"]) * delivery_fit
                    + float(rng.normal(0, 0.35))
                )
                utilities.append(utility)

                restaurant_id = str(restaurant["restaurant_id"])
                representative_item = cuisine_menu_by_restaurant.get(
                    (restaurant_id, query_cuisine),
                    default_menu_by_restaurant[restaurant_id],
                )

                feature_rows.append(
                    {
                        "session_id": session_id,
                        "user_id": user["user_id"],
                        "timestamp": base_timestamp + pd.Timedelta(hours=session_idx),
                        "query": query_cuisine,
                        "restaurant_id": restaurant_id,
                        "restaurant_name": restaurant["restaurant_name"],
                        "menu_item_id": representative_item["menu_item_id"],
                        "item_name": representative_item["item_name"],
                        "city": city,
                        "area": area,
                        "restaurant_city": restaurant["city"],
                        "restaurant_area": restaurant["area"],
                        "price": float(restaurant["price"]),
                        "avg_rating": float(restaurant["avg_rating"]),
                        "total_ratings": int(restaurant["total_ratings"]),
                        "delivery_time": int(restaurant["delivery_time"]),
                        "price_band": restaurant["price_band"],
                        "user_price_preference": user["price_preference"],
                        "rating_sensitivity": float(user["rating_sensitivity"]),
                        "popularity_sensitivity": float(user["popularity_sensitivity"]),
                        "delivery_sensitivity": float(user["delivery_sensitivity"]),
                        "locality_bias": float(user["locality_bias"]),
                        "cuisine_match": cuisine_match,
                        "preference_match": preference_match,
                        "city_match": city_match,
                        "area_match": area_match,
                        "price_fit": price_fit,
                        "rating_norm": float(restaurant["rating_norm"]),
                        "popularity_norm": float(restaurant["popularity_norm"]),
                        "delivery_norm": float(restaurant["delivery_norm"]),
                    }
                )

            utility_array = np.array(utilities)
            ordered_idx = _softmax_sample(utility_array, rng)
            selected_clicks = max(0, min(clicks_per_session, len(utility_array)))
            clicked_idx = set(np.argsort(utility_array)[-selected_clicks:].tolist()) if selected_clicks else set()
            clicked_idx.add(ordered_idx)

            for candidate_idx, row in enumerate(feature_rows):
                if candidate_idx == ordered_idx:
                    label = 2
                    event_type = "order"
                elif candidate_idx in clicked_idx:
                    label = 1
                    event_type = "click"
                else:
                    label = 0
                    event_type = "impression"
                row["label"] = label
                row["event_type"] = event_type
                row["simulated_utility"] = float(utility_array[candidate_idx])
                rows.append(row)

    return pd.DataFrame(rows)


def split_by_session_time(interactions: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based split at session level."""

    sessions = interactions[["session_id", "timestamp"]].drop_duplicates().sort_values("timestamp")
    split_at = int(len(sessions) * (1 - test_size))
    train_sessions = set(sessions.iloc[:split_at]["session_id"])
    train = interactions.loc[interactions["session_id"].isin(train_sessions)].copy()
    test = interactions.loc[~interactions["session_id"].isin(train_sessions)].copy()
    return train, test


def build_feature_matrix(frame: pd.DataFrame) -> RankingData:
    """Build numeric ranker features and XGBoost group sizes."""

    feature_columns = [
        "price",
        "avg_rating",
        "total_ratings",
        "delivery_time",
        "rating_sensitivity",
        "popularity_sensitivity",
        "delivery_sensitivity",
        "locality_bias",
        "cuisine_match",
        "preference_match",
        "city_match",
        "area_match",
        "price_fit",
        "rating_norm",
        "popularity_norm",
        "delivery_norm",
    ]
    ordered = frame.sort_values("session_id", kind="mergesort").reset_index(drop=True)
    groups = ordered.groupby("session_id", sort=False).size().astype(int).tolist()
    x = ordered[feature_columns].astype(float)
    y = ordered["label"].astype(int)
    return RankingData(frame=ordered, x=x, y=y, groups=groups, feature_columns=feature_columns)


def train_xgboost_ranker(train_frame: pd.DataFrame, random_state: int = 42):
    """Train an XGBoost LambdaMART-style ranker."""

    try:
        from xgboost import XGBRanker
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for model training. Install it with `pip install -r requirements.txt`."
        ) from exc

    ranking_data = build_feature_matrix(train_frame)
    model = XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@10",
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=random_state,
    )
    model.fit(ranking_data.x, ranking_data.y, group=ranking_data.groups, verbose=False)
    return model, ranking_data.feature_columns


def score_xgboost_ranker(model, frame: pd.DataFrame, score_column: str = "xgboost_score") -> pd.DataFrame:
    """Score rows with XGBoost while preserving prediction-to-row alignment."""

    ranking_data = build_feature_matrix(frame)
    scored = ranking_data.frame.copy()
    scored[score_column] = model.predict(ranking_data.x)
    return scored


def evaluate_ranking(frame: pd.DataFrame, score_column: str, k: int = 10) -> dict[str, float]:
    """Evaluate a score column with common top-k ranking metrics."""

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    average_precisions: list[float] = []
    ndcg_scores: list[float] = []

    for _, group in frame.groupby("session_id"):
        ranked = group.sort_values(score_column, ascending=False)
        labels = ranked["label"].to_numpy()
        top_labels = labels[:k]
        relevant = labels > 0
        top_relevant = top_labels > 0

        precision_scores.append(float(top_relevant.sum() / k))
        recall_scores.append(float(top_relevant.sum() / max(1, relevant.sum())))

        hits = 0
        precision_at_hits: list[float] = []
        for rank, label in enumerate(top_labels, start=1):
            if label > 0:
                hits += 1
                precision_at_hits.append(hits / rank)
        average_precisions.append(float(np.mean(precision_at_hits)) if precision_at_hits else 0.0)

        gains = (2**top_labels - 1) / np.log2(np.arange(2, len(top_labels) + 2))
        ideal_labels = np.sort(labels)[::-1][:k]
        ideal_gains = (2**ideal_labels - 1) / np.log2(np.arange(2, len(ideal_labels) + 2))
        ideal_dcg = ideal_gains.sum()
        ndcg_scores.append(float(gains.sum() / ideal_dcg) if ideal_dcg > 0 else 0.0)

    return {
        f"precision@{k}": float(np.mean(precision_scores)),
        f"recall@{k}": float(np.mean(recall_scores)),
        f"map@{k}": float(np.mean(average_precisions)),
        f"ndcg@{k}": float(np.mean(ndcg_scores)),
    }


def add_baseline_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Add transparent baseline ranking scores for comparison."""

    scored = frame.copy()
    scored["popularity_score"] = scored["rating_norm"] + scored["popularity_norm"]
    scored["content_score"] = (
        2.0 * scored["cuisine_match"]
        + scored["preference_match"]
        + scored["price_fit"]
        + scored["area_match"]
        - scored["delivery_norm"]
    )
    return scored


def format_metrics(metrics_by_model: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Return metrics as a display-friendly table."""

    return pd.DataFrame(metrics_by_model).T.sort_values("ndcg@10", ascending=False)


def sample_recommendations(frame: pd.DataFrame, score_column: str, session_id: str, top_k: int = 10) -> pd.DataFrame:
    """Display recommendations for one session."""

    columns = [
        "query",
        "restaurant_name",
        "item_name",
        "restaurant_area",
        "price",
        "avg_rating",
        "delivery_time",
        "event_type",
        score_column,
    ]
    return (
        frame.loc[frame["session_id"] == session_id]
        .sort_values(score_column, ascending=False)
        .head(top_k)[columns]
        .reset_index(drop=True)
    )
