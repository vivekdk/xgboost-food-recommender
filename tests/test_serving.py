import pandas as pd

from food_recommender.serving import (
    build_live_ranking_frame,
    menu_mapping,
    parse_json_list,
    rank_restaurants_for_user,
    restaurant_mapping,
)


def test_parse_json_list_handles_csv_and_json_values():
    assert parse_json_list('["Biryani", "North Indian"]') == ["biryani", "north indian"]
    assert parse_json_list("biryani, chinese") == ["biryani", "chinese"]
    assert parse_json_list(["Pizza", "Cafe"]) == ["pizza", "cafe"]
    assert parse_json_list(None) == []


def test_build_live_ranking_frame_matches_pipeline_features():
    user = {
        "user_id": "U0001",
        "home_city": "Bangalore",
        "home_area": "Indiranagar",
        "preferred_cuisines": ["biryani", "north indian"],
        "price_preference": "mid",
        "rating_sensitivity": 1.2,
        "popularity_sensitivity": 0.9,
        "delivery_sensitivity": 1.1,
        "locality_bias": 1.4,
    }
    restaurants = pd.DataFrame(
        [
            {
                "restaurant_id": "R1",
                "restaurant_name": "Biryani House",
                "city": "Bangalore",
                "area": "Indiranagar",
                "food_type": "Biryani,North Indian",
                "cuisine_list": ["biryani", "north indian"],
                "primary_cuisine": "biryani",
                "price": 350.0,
                "avg_rating": 4.4,
                "total_ratings": 1200,
                "delivery_time": 32,
                "price_band": "mid",
                "rating_norm": 0.8,
                "popularity_norm": 0.7,
                "delivery_norm": 0.3,
            }
        ]
    )
    menu_items = pd.DataFrame(
        [
            {
                "menu_item_id": "M1",
                "restaurant_id": "R1",
                "item_name": "Chicken Dum Biryani",
                "cuisine": "biryani",
                "category": "main",
            }
        ]
    )

    live_frame = build_live_ranking_frame(user, restaurants, menu_items, query="biryani")

    assert live_frame.loc[0, "cuisine_match"] == 1.0
    assert live_frame.loc[0, "preference_match"] == 1.0
    assert live_frame.loc[0, "city_match"] == 1.0
    assert live_frame.loc[0, "area_match"] == 1.0
    assert live_frame.loc[0, "price_fit"] == 1.0
    assert live_frame.loc[0, "item_name"] == "Chicken Dum Biryani"
    assert live_frame.loc[0, "label"] == 0


def test_elasticsearch_mappings_include_lexical_phonetic_search_fields():
    restaurant_properties = restaurant_mapping()["mappings"]["properties"]
    menu_properties = menu_mapping()["mappings"]["properties"]
    synonyms = restaurant_mapping()["settings"]["analysis"]["filter"]["food_synonyms"]["synonyms"]

    assert "food_phonetic" in restaurant_mapping()["settings"]["analysis"]["filter"]
    assert "paneer, panneer, panir, panner" in synonyms
    assert restaurant_properties["restaurant_name"]["fields"]["phonetic"]["analyzer"] == "food_phonetic_analyzer"
    assert restaurant_properties["restaurant_name"]["fields"]["autocomplete"]["analyzer"] == "food_autocomplete_analyzer"
    assert restaurant_properties["food_type"]["analyzer"] == "food_text_analyzer"
    assert menu_properties["item_name"]["fields"]["phonetic"]["analyzer"] == "food_phonetic_analyzer"
    assert menu_properties["cuisine"]["fields"]["autocomplete"]["analyzer"] == "food_autocomplete_analyzer"


def test_rank_restaurants_for_user_returns_xgboost_sorted_candidates():
    class DeliveryTimeModel:
        def predict(self, x):
            return -x["delivery_time"].to_numpy()

    user = {
        "user_id": "U0001",
        "home_city": "Bangalore",
        "home_area": "Indiranagar",
        "preferred_cuisines": ["biryani"],
        "price_preference": "mid",
    }
    restaurants = [
        {
            "restaurant_id": "R1",
            "restaurant_name": "Slow Biryani",
            "city": "Bangalore",
            "area": "Indiranagar",
            "food_type": "Biryani",
            "cuisine_list": ["biryani"],
            "price": 300.0,
            "avg_rating": 4.1,
            "total_ratings": 200,
            "delivery_time": 50,
            "price_band": "mid",
            "rating_norm": 0.6,
            "popularity_norm": 0.4,
            "delivery_norm": 0.8,
        },
        {
            "restaurant_id": "R2",
            "restaurant_name": "Fast Biryani",
            "city": "Bangalore",
            "area": "Indiranagar",
            "food_type": "Biryani",
            "cuisine_list": ["biryani"],
            "price": 300.0,
            "avg_rating": 4.1,
            "total_ratings": 200,
            "delivery_time": 20,
            "price_band": "mid",
            "rating_norm": 0.6,
            "popularity_norm": 0.4,
            "delivery_norm": 0.2,
        },
    ]
    menu_items = pd.DataFrame(
        [
            {"menu_item_id": "M1", "restaurant_id": "R1", "item_name": "Biryani", "cuisine": "biryani"},
            {"menu_item_id": "M2", "restaurant_id": "R2", "item_name": "Biryani", "cuisine": "biryani"},
        ]
    )

    ranked = rank_restaurants_for_user(DeliveryTimeModel(), user, restaurants, menu_items, query="biryani")

    assert ranked.loc[0, "restaurant_id"] == "R2"
    assert "xgboost_score" in ranked.columns
