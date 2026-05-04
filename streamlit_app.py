from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from food_recommender.serving import (
    create_elasticsearch_client,
    fetch_filter_values,
    fetch_menu_items_for_restaurants,
    fetch_users,
    load_xgboost_ranker,
    parse_json_list,
    rank_restaurants_for_user,
    search_candidate_restaurants,
)


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "xgboost_ranker.json"


@st.cache_resource(show_spinner=False)
def cached_es_client():
    return create_elasticsearch_client()


@st.cache_resource(show_spinner=False)
def cached_model():
    return load_xgboost_ranker(MODEL_PATH)


@st.cache_data(ttl=60, show_spinner=False)
def cached_users() -> list[dict]:
    return fetch_users(cached_es_client())


@st.cache_data(ttl=60, show_spinner=False)
def cached_filter_values() -> dict[str, list[str]]:
    return fetch_filter_values(cached_es_client())


def user_label(user: dict) -> str:
    cuisines = ", ".join(parse_json_list(user.get("preferred_cuisines"))[:3])
    location = f"{user.get('home_city', '')} / {user.get('home_area', '')}".strip(" /")
    return f"{user.get('user_id')} - {location} - {cuisines}"


def display_ranked_results(ranked: pd.DataFrame, top_k: int) -> None:
    display_columns = [
        "restaurant_name",
        "item_name",
        "food_type",
        "restaurant_area",
        "restaurant_city",
        "price",
        "avg_rating",
        "delivery_time",
        "xgboost_score",
        "_es_score",
    ]
    present_columns = [column for column in display_columns if column in ranked.columns]
    table = ranked.head(top_k)[present_columns].copy()
    if "xgboost_score" in table:
        table["xgboost_score"] = table["xgboost_score"].round(4)
    if "_es_score" in table:
        table["_es_score"] = table["_es_score"].round(4)
    st.dataframe(table, use_container_width=True, hide_index=True)

    for _, row in ranked.head(min(top_k, 8)).iterrows():
        with st.container(border=True):
            left, middle, right = st.columns([2.0, 1.2, 1.0])
            left.subheader(str(row.get("restaurant_name", "")))
            left.caption(str(row.get("food_type", "")))
            middle.metric("Rating", f"{float(row.get('avg_rating', 0)):.1f}")
            middle.caption(f"{row.get('restaurant_area', '')}, {row.get('restaurant_city', '')}")
            right.metric("XGBoost", f"{float(row.get('xgboost_score', 0)):.3f}")
            right.caption(f"{int(row.get('delivery_time', 0))} min | Rs. {float(row.get('price', 0)):.0f}")
            if row.get("item_name"):
                st.write(f"Suggested menu item: **{row.get('item_name')}**")


def main() -> None:
    st.set_page_config(page_title="Food Recommender", layout="wide")
    st.title("Food Recommender")

    try:
        es = cached_es_client()
        if not es.ping():
            st.error("Elasticsearch is not reachable. Set ELASTICSEARCH_URL or start your local cluster.")
            st.stop()
        model = cached_model()
        users = cached_users()
        filter_values = cached_filter_values()
    except FileNotFoundError:
        st.error("Model artifact is missing. Run `python3 scripts/train_xgboost_model.py` first.")
        st.stop()
    except Exception as exc:
        st.error(f"Serving setup failed: {exc}")
        st.stop()

    if not users:
        st.error("No users found in Elasticsearch. Run `python3 scripts/index_elasticsearch.py --reset`.")
        st.stop()

    with st.sidebar:
        st.header("User")
        selected_user_id = st.selectbox(
            "Login as",
            [user["user_id"] for user in users],
            format_func=lambda user_id: user_label(next(user for user in users if user["user_id"] == user_id)),
        )
        user = next(item for item in users if item["user_id"] == selected_user_id)
        preferred_cuisines = parse_json_list(user.get("preferred_cuisines"))
        st.write("Preferred cuisines")
        st.caption(", ".join(preferred_cuisines))
        st.write("Price preference")
        st.caption(str(user.get("price_preference", "")))

        st.header("Filters")
        cities = [""] + filter_values.get("cities", [])
        default_city_index = cities.index(user.get("home_city")) if user.get("home_city") in cities else 0
        city = st.selectbox("City", cities, index=default_city_index, format_func=lambda value: value or "Any city")
        price_bands = [""] + filter_values.get("price_bands", [])
        price_band = st.selectbox("Price band", price_bands, format_func=lambda value: value or "Any price")
        veg_only = st.checkbox("Veg menu items only", value=bool(user.get("veg_preference", False)))
        candidate_size = st.slider("Candidates from Elasticsearch", min_value=25, max_value=300, value=150, step=25)
        top_k = st.slider("Results to show", min_value=5, max_value=30, value=10, step=5)

    query = st.text_input("Search restaurants, cuisines, or dishes", placeholder="Try biryani, dosa, pizza, paneer...")

    with st.spinner("Retrieving candidates from Elasticsearch and reranking with XGBoost..."):
        restaurants = search_candidate_restaurants(
            es,
            user=user,
            query=query,
            city=city or None,
            price_band=price_band or None,
            veg_only=veg_only,
            size=candidate_size,
        )
        restaurant_ids = [restaurant["restaurant_id"] for restaurant in restaurants]
        menu_items = fetch_menu_items_for_restaurants(es, restaurant_ids)
        ranked = rank_restaurants_for_user(model, user, restaurants, menu_items, query=query)

    if ranked.empty:
        st.warning("No matching restaurants found. Try a broader search or remove filters.")
        st.stop()

    st.caption(f"Showing XGBoost reranked results from {len(restaurants)} Elasticsearch candidates.")
    display_ranked_results(ranked, top_k=top_k)


if __name__ == "__main__":
    main()
