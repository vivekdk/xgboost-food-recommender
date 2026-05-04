from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from food_recommender.pipeline import score_xgboost_ranker


RESTAURANT_INDEX = "food_restaurants"
MENU_INDEX = "food_menu_items"
USER_INDEX = "food_users"


def parse_json_list(value: Any) -> list[str]:
    """Parse list-like CSV/Elasticsearch values into normalized strings."""

    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(item).strip().lower() for item in value if str(item).strip()]

    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [part.strip() for part in text.split(",")]

    if isinstance(parsed, list):
        return [str(item).strip().lower() for item in parsed if str(item).strip()]
    return [str(parsed).strip().lower()] if str(parsed).strip() else []


def load_generated_tables(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load generated CSV files and normalize fields used by serving."""

    base = Path(data_dir)
    restaurants = pd.read_csv(base / "restaurants.csv")
    menu_items = pd.read_csv(base / "menu_items.csv")
    users = pd.read_csv(base / "users.csv")

    restaurants["restaurant_id"] = restaurants["restaurant_id"].astype(str)
    restaurants["cuisine_list"] = restaurants["cuisine_list"].apply(parse_json_list)
    menu_items["restaurant_id"] = menu_items["restaurant_id"].astype(str)
    users["preferred_cuisines"] = users["preferred_cuisines"].apply(parse_json_list)
    return restaurants, menu_items, users


def create_elasticsearch_client():
    """Create an Elasticsearch client from environment variables."""

    try:
        from elasticsearch import Elasticsearch
    except ImportError as exc:
        raise ImportError(
            "elasticsearch is required for indexing and serving. Install it with `pip install -r requirements.txt`."
        ) from exc

    url = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    api_key = os.getenv("ELASTICSEARCH_API_KEY")
    username = os.getenv("ELASTICSEARCH_USERNAME")
    password = os.getenv("ELASTICSEARCH_PASSWORD")

    kwargs: dict[str, Any] = {"request_timeout": 30}
    if api_key:
        kwargs["api_key"] = api_key
    elif username and password:
        kwargs["basic_auth"] = (username, password)

    return Elasticsearch(url, **kwargs)


def load_xgboost_ranker(model_path: str | Path):
    """Load a saved XGBRanker model artifact."""

    try:
        from xgboost import XGBRanker
    except ImportError as exc:
        raise ImportError("xgboost is required for serving recommendations.") from exc

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing model artifact: {path}")
    model = XGBRanker()
    model.load_model(path)
    return model


def search_analysis_settings() -> dict[str, Any]:
    """Analysis settings for lexical, synonym, phonetic, and autocomplete search."""

    return {
        "analysis": {
            "filter": {
                "food_synonyms": {
                    "type": "synonym",
                    "synonyms": [
                        "biryani, biriyani, biryanee",
                        "paneer, panneer, panir, panner",
                        "dosa, dosai",
                        "idli, idly",
                        "chaat, chat",
                        "chole, choley",
                        "paratha, parotta, parantha",
                        "noodles, noddles",
                        "pizza, piza",
                        "burger, burgr",
                    ],
                },
                "food_phonetic": {
                    "type": "phonetic",
                    "encoder": "double_metaphone",
                    "replace": True,
                },
                "food_edge_ngram": {
                    "type": "edge_ngram",
                    "min_gram": 2,
                    "max_gram": 20,
                },
            },
            "analyzer": {
                "food_text_analyzer": {
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding", "food_synonyms"],
                },
                "food_phonetic_analyzer": {
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding", "food_phonetic"],
                },
                "food_autocomplete_analyzer": {
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding", "food_edge_ngram"],
                },
            },
        }
    }


def text_search_field(keyword: bool = False) -> dict[str, Any]:
    """Reusable text field with lexical, phonetic, and autocomplete subfields."""

    fields: dict[str, Any] = {
        "phonetic": {"type": "text", "analyzer": "food_phonetic_analyzer"},
        "autocomplete": {
            "type": "text",
            "analyzer": "food_autocomplete_analyzer",
            "search_analyzer": "food_text_analyzer",
        },
    }
    if keyword:
        fields["keyword"] = {"type": "keyword"}
    return {"type": "text", "analyzer": "food_text_analyzer", "fields": fields}


def keyword_search_field() -> dict[str, Any]:
    """Reusable keyword field with searchable text subfields."""

    return {
        "type": "keyword",
        "fields": {
            "text": {"type": "text", "analyzer": "food_text_analyzer"},
            "phonetic": {"type": "text", "analyzer": "food_phonetic_analyzer"},
            "autocomplete": {
                "type": "text",
                "analyzer": "food_autocomplete_analyzer",
                "search_analyzer": "food_text_analyzer",
            },
        },
    }


def restaurant_mapping() -> dict[str, Any]:
    return {
        "settings": {"index": {"number_of_replicas": 0}, **search_analysis_settings()},
        "mappings": {
            "properties": {
                "restaurant_id": {"type": "keyword"},
                "restaurant_name": text_search_field(keyword=True),
                "area": keyword_search_field(),
                "city": keyword_search_field(),
                "food_type": text_search_field(),
                "cuisine_list": keyword_search_field(),
                "primary_cuisine": keyword_search_field(),
                "price_band": {"type": "keyword"},
                "address": text_search_field(),
                "price": {"type": "float"},
                "avg_rating": {"type": "float"},
                "total_ratings": {"type": "integer"},
                "delivery_time": {"type": "integer"},
                "rating_norm": {"type": "float"},
                "popularity_norm": {"type": "float"},
                "delivery_norm": {"type": "float"},
            }
        }
    }


def menu_mapping() -> dict[str, Any]:
    return {
        "settings": {"index": {"number_of_replicas": 0}, **search_analysis_settings()},
        "mappings": {
            "properties": {
                "menu_item_id": {"type": "keyword"},
                "restaurant_id": {"type": "keyword"},
                "item_name": text_search_field(keyword=True),
                "cuisine": keyword_search_field(),
                "category": keyword_search_field(),
                "veg_flag": {"type": "boolean"},
                "item_price": {"type": "float"},
                "spice_level": {"type": "keyword"},
            }
        }
    }


def user_mapping() -> dict[str, Any]:
    return {
        "settings": {"index": {"number_of_replicas": 0}},
        "mappings": {
            "properties": {
                "user_id": {"type": "keyword"},
                "home_city": {"type": "keyword"},
                "home_area": {"type": "keyword"},
                "preferred_cuisines": {"type": "keyword"},
                "price_preference": {"type": "keyword"},
                "rating_sensitivity": {"type": "float"},
                "popularity_sensitivity": {"type": "float"},
                "delivery_sensitivity": {"type": "float"},
                "locality_bias": {"type": "float"},
                "veg_preference": {"type": "boolean"},
            }
        }
    }


def _clean_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_clean_value(item) for item in value.tolist()]
    if isinstance(value, list):
        return [_clean_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _clean_value(item) for key, item in value.items()}
    return value


def dataframe_documents(frame: pd.DataFrame, id_field: str) -> list[dict[str, Any]]:
    """Convert a dataframe to Elasticsearch bulk index actions."""

    records = frame.replace({pd.NA: None}).to_dict("records")
    actions: list[dict[str, Any]] = []
    for record in records:
        source = {key: _clean_value(value) for key, value in record.items()}
        actions.append({"_id": str(source[id_field]), "_source": source})
    return actions


def recreate_index(es, index_name: str, mapping: dict[str, Any], reset: bool = False) -> None:
    """Create an index, optionally deleting the existing one first."""

    if reset and es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
    if not es.indices.exists(index=index_name):
        es.indices.create(index=index_name, **mapping)


def index_dataframe(es, index_name: str, frame: pd.DataFrame, id_field: str, batch_size: int = 500) -> int:
    """Bulk index a dataframe into Elasticsearch."""

    try:
        from elasticsearch.helpers import bulk
    except ImportError as exc:
        raise ImportError("elasticsearch helpers are required for indexing.") from exc

    actions = []
    for action in dataframe_documents(frame, id_field):
        actions.append({"_index": index_name, **action})

    success, _ = bulk(es, actions, chunk_size=batch_size, refresh=True)
    return int(success)


def index_generated_tables(
    es,
    restaurants: pd.DataFrame,
    menu_items: pd.DataFrame,
    users: pd.DataFrame,
    reset: bool = False,
    batch_size: int = 500,
) -> dict[str, int]:
    """Create indices and index generated recommender entities."""

    recreate_index(es, RESTAURANT_INDEX, restaurant_mapping(), reset=reset)
    recreate_index(es, MENU_INDEX, menu_mapping(), reset=reset)
    recreate_index(es, USER_INDEX, user_mapping(), reset=reset)

    return {
        RESTAURANT_INDEX: index_dataframe(es, RESTAURANT_INDEX, restaurants, "restaurant_id", batch_size),
        MENU_INDEX: index_dataframe(es, MENU_INDEX, menu_items, "menu_item_id", batch_size),
        USER_INDEX: index_dataframe(es, USER_INDEX, users, "user_id", batch_size),
    }


def fetch_users(es, size: int = 5000) -> list[dict[str, Any]]:
    response = es.search(
        index=USER_INDEX,
        size=size,
        sort=["user_id:asc"],
        query={"match_all": {}},
    )
    return [hit["_source"] for hit in response["hits"]["hits"]]


def fetch_filter_values(es) -> dict[str, list[str]]:
    response = es.search(
        index=RESTAURANT_INDEX,
        size=0,
        aggs={
            "cities": {"terms": {"field": "city", "size": 1000}},
            "price_bands": {"terms": {"field": "price_band", "size": 10}},
        },
    )
    return {
        "cities": [bucket["key"] for bucket in response["aggregations"]["cities"]["buckets"]],
        "price_bands": [bucket["key"] for bucket in response["aggregations"]["price_bands"]["buckets"]],
    }


def _menu_restaurant_ids(es, query: str, veg_only: bool, size: int = 500) -> list[str]:
    filters = [{"term": {"veg_flag": True}}] if veg_only else []
    if query:
        menu_query: dict[str, Any] = {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": [
                                "item_name^5",
                                "item_name.autocomplete^3",
                                "item_name.phonetic^2",
                                "cuisine.text^3",
                                "cuisine.autocomplete^2",
                                "cuisine.phonetic^1.5",
                                "category.text",
                                "category.phonetic",
                                "spice_level",
                            ],
                            "fuzziness": "AUTO",
                        }
                    }
                ],
                "filter": filters,
            }
        }
    else:
        menu_query = {"bool": {"must": [{"match_all": {}}], "filter": filters}}

    response = es.search(index=MENU_INDEX, size=size, query=menu_query, _source=["restaurant_id"])
    return list({str(hit["_source"]["restaurant_id"]) for hit in response["hits"]["hits"]})


def search_candidate_restaurants(
    es,
    user: dict[str, Any],
    query: str = "",
    city: str | None = None,
    price_band: str | None = None,
    veg_only: bool = False,
    size: int = 150,
) -> list[dict[str, Any]]:
    """Retrieve restaurant candidates from Elasticsearch for XGBoost reranking."""

    query = query.strip()
    preferred_cuisines = parse_json_list(user.get("preferred_cuisines"))
    menu_restaurant_ids = (
        _menu_restaurant_ids(es, query, veg_only=veg_only, size=max(size * 3, 200))
        if query or veg_only
        else []
    )

    filters: list[dict[str, Any]] = []
    if city:
        filters.append({"term": {"city": city}})
    if price_band:
        filters.append({"term": {"price_band": price_band}})
    if veg_only:
        if not menu_restaurant_ids:
            return []
        filters.append({"terms": {"restaurant_id": menu_restaurant_ids}})

    should: list[dict[str, Any]] = []
    if preferred_cuisines:
        should.append({"terms": {"cuisine_list": preferred_cuisines, "boost": 2.0}})
    if user.get("home_city"):
        should.append({"term": {"city": {"value": user["home_city"], "boost": 1.4}}})
    if user.get("home_area"):
        should.append({"term": {"area": {"value": user["home_area"], "boost": 1.2}}})
    if menu_restaurant_ids:
        should.append({"terms": {"restaurant_id": menu_restaurant_ids, "boost": 8.0}})

    if query:
        query_should: list[dict[str, Any]] = [
            {
                "multi_match": {
                    "query": query,
                    "fields": [
                        "restaurant_name^5",
                        "restaurant_name.autocomplete^3",
                        "restaurant_name.phonetic^1.5",
                        "food_type^3",
                        "food_type.autocomplete^2",
                        "food_type.phonetic",
                        "cuisine_list.text^3",
                        "cuisine_list.autocomplete^2",
                        "cuisine_list.phonetic",
                        "primary_cuisine.text^2",
                        "primary_cuisine.phonetic",
                        "address",
                        "address.autocomplete",
                        "area.text^1.5",
                        "area.autocomplete",
                        "city.text",
                        "city.autocomplete",
                    ],
                    "fuzziness": "AUTO",
                }
            }
        ]
        if menu_restaurant_ids:
            query_should.append({"terms": {"restaurant_id": menu_restaurant_ids, "boost": 10.0}})
        must: list[dict[str, Any]] = [{"bool": {"should": query_should, "minimum_should_match": 1}}]
        minimum_should_match = 0
    else:
        must = [{"match_all": {}}]
        minimum_should_match = 0

    es_query = {
        "bool": {
            "must": must,
            "filter": filters,
            "should": should,
            "minimum_should_match": minimum_should_match,
        }
    }
    response = es.search(index=RESTAURANT_INDEX, size=size, query=es_query)

    restaurants: list[dict[str, Any]] = []
    seen: set[str] = set()
    for hit in response["hits"]["hits"]:
        source = hit["_source"]
        source["_es_score"] = hit.get("_score", 0.0)
        source["restaurant_id"] = str(source["restaurant_id"])
        source["cuisine_list"] = parse_json_list(source.get("cuisine_list"))
        restaurants.append(source)
        seen.add(source["restaurant_id"])

    if query and menu_restaurant_ids:
        missing_ids = [restaurant_id for restaurant_id in menu_restaurant_ids if restaurant_id not in seen]
        if missing_ids:
            extra = es.search(
                index=RESTAURANT_INDEX,
                size=max(0, size - len(restaurants)),
                query={"bool": {"filter": filters + [{"terms": {"restaurant_id": missing_ids}}]}},
            )
            for hit in extra["hits"]["hits"]:
                source = hit["_source"]
                source["_es_score"] = hit.get("_score", 0.0)
                source["restaurant_id"] = str(source["restaurant_id"])
                source["cuisine_list"] = parse_json_list(source.get("cuisine_list"))
                restaurants.append(source)

    return restaurants[:size]


def fetch_menu_items_for_restaurants(es, restaurant_ids: list[str], size: int = 1000) -> pd.DataFrame:
    if not restaurant_ids:
        return pd.DataFrame()
    response = es.search(
        index=MENU_INDEX,
        size=size,
        query={"terms": {"restaurant_id": [str(restaurant_id) for restaurant_id in restaurant_ids]}},
    )
    records = [hit["_source"] for hit in response["hits"]["hits"]]
    if not records:
        return pd.DataFrame()
    menu_items = pd.DataFrame(records)
    menu_items["restaurant_id"] = menu_items["restaurant_id"].astype(str)
    return menu_items


def _matching_menu_item(menu_items: pd.DataFrame, restaurant_id: str, query: str, preferred_cuisines: list[str]) -> dict[str, Any]:
    restaurant_menu = menu_items.loc[menu_items["restaurant_id"].astype(str) == str(restaurant_id)].copy()
    if restaurant_menu.empty:
        return {"menu_item_id": "", "item_name": "", "cuisine": ""}

    query_text = query.strip().lower()
    if query_text:
        item_name = restaurant_menu.get("item_name", pd.Series("", index=restaurant_menu.index)).fillna("").str.lower()
        cuisine = restaurant_menu.get("cuisine", pd.Series("", index=restaurant_menu.index)).fillna("").str.lower()
        category = restaurant_menu.get("category", pd.Series("", index=restaurant_menu.index)).fillna("").str.lower()
        text_columns = item_name + " " + cuisine + " " + category
        matches = restaurant_menu.loc[text_columns.str.contains(query_text, regex=False)]
        if not matches.empty:
            return matches.iloc[0].to_dict()

    if preferred_cuisines:
        preferred = restaurant_menu.loc[restaurant_menu["cuisine"].fillna("").str.lower().isin(preferred_cuisines)]
        if not preferred.empty:
            return preferred.iloc[0].to_dict()

    return restaurant_menu.iloc[0].to_dict()


def build_live_ranking_frame(
    user: dict[str, Any],
    restaurants: pd.DataFrame,
    menu_items: pd.DataFrame,
    query: str = "",
    session_id: str = "streamlit_live_session",
) -> pd.DataFrame:
    """Build XGBoost-compatible candidate rows for live recommendation."""

    preferred_cuisines = parse_json_list(user.get("preferred_cuisines"))
    query_text = query.strip().lower()
    rows: list[dict[str, Any]] = []

    for restaurant in restaurants.to_dict("records"):
        restaurant_id = str(restaurant["restaurant_id"])
        cuisines = set(parse_json_list(restaurant.get("cuisine_list")))
        if not cuisines and restaurant.get("food_type"):
            cuisines = set(parse_json_list(restaurant["food_type"]))
        primary_cuisine = str(restaurant.get("primary_cuisine") or (next(iter(cuisines)) if cuisines else "general"))
        representative_item = _matching_menu_item(menu_items, restaurant_id, query, preferred_cuisines)

        if query_text:
            cuisine_match = float(any(query_text in cuisine or cuisine in query_text for cuisine in cuisines))
        else:
            cuisine_match = float(bool(cuisines.intersection(preferred_cuisines)))
        preference_match = float(bool(cuisines.intersection(preferred_cuisines)))
        city_match = float(str(restaurant.get("city", "")) == str(user.get("home_city", "")))
        area_match = float(str(restaurant.get("area", "")) == str(user.get("home_area", "")))
        price_fit = float(str(restaurant.get("price_band", "")) == str(user.get("price_preference", "")))

        rows.append(
            {
                "session_id": session_id,
                "user_id": user.get("user_id", ""),
                "timestamp": datetime.now(UTC).isoformat(),
                "query": query_text or ",".join(preferred_cuisines[:2]),
                "restaurant_id": restaurant_id,
                "restaurant_name": restaurant.get("restaurant_name", ""),
                "menu_item_id": representative_item.get("menu_item_id", ""),
                "item_name": representative_item.get("item_name", ""),
                "city": user.get("home_city", ""),
                "area": user.get("home_area", ""),
                "restaurant_city": restaurant.get("city", ""),
                "restaurant_area": restaurant.get("area", ""),
                "price": float(restaurant.get("price") or 0),
                "avg_rating": float(restaurant.get("avg_rating") or 0),
                "total_ratings": int(restaurant.get("total_ratings") or 0),
                "delivery_time": int(restaurant.get("delivery_time") or 0),
                "price_band": restaurant.get("price_band", ""),
                "user_price_preference": user.get("price_preference", ""),
                "rating_sensitivity": float(user.get("rating_sensitivity") or 1.0),
                "popularity_sensitivity": float(user.get("popularity_sensitivity") or 1.0),
                "delivery_sensitivity": float(user.get("delivery_sensitivity") or 1.0),
                "locality_bias": float(user.get("locality_bias") or 1.0),
                "cuisine_match": cuisine_match,
                "preference_match": preference_match,
                "city_match": city_match,
                "area_match": area_match,
                "price_fit": price_fit,
                "rating_norm": float(restaurant.get("rating_norm") or 0),
                "popularity_norm": float(restaurant.get("popularity_norm") or 0),
                "delivery_norm": float(restaurant.get("delivery_norm") or 0),
                "label": 0,
                "event_type": "candidate",
                "simulated_utility": 0.0,
                "primary_cuisine": primary_cuisine,
                "food_type": restaurant.get("food_type", ""),
                "address": restaurant.get("address", ""),
                "_es_score": float(restaurant.get("_es_score") or 0.0),
            }
        )

    return pd.DataFrame(rows)


def rank_restaurants_for_user(
    model,
    user: dict[str, Any],
    restaurants: list[dict[str, Any]] | pd.DataFrame,
    menu_items: pd.DataFrame,
    query: str = "",
) -> pd.DataFrame:
    """Rerank Elasticsearch candidates with the trained XGBoost ranker."""

    restaurant_frame = pd.DataFrame(restaurants)
    if restaurant_frame.empty:
        return pd.DataFrame()
    restaurant_frame["restaurant_id"] = restaurant_frame["restaurant_id"].astype(str)

    ranking_frame = build_live_ranking_frame(user, restaurant_frame, menu_items, query=query)
    if ranking_frame.empty:
        return ranking_frame

    scored = score_xgboost_ranker(model, ranking_frame, score_column="xgboost_score")
    return scored.sort_values("xgboost_score", ascending=False).reset_index(drop=True)
