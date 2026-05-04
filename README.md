# XGBoost Food Recommender

An end-to-end food recommendation demo built from the Public restaurant dataset.

The source dataset contains restaurant-level information, but it does not include menu items or real user search/click/order logs. This project fills those gaps with synthetic menu, user, and interaction generation so the recommendation workflow can be demonstrated from data preparation through serving.

The current recommender uses XGBoost learning-to-rank. Elasticsearch is used as the serving/search layer, and Streamlit provides a simple demo UI where a synthetic user can search restaurants and view personalized rankings.

## What This Project Includes

- Synthetic menu generation from restaurant cuisines and price bands.
- Synthetic user profiles with cuisine, location, price, rating, delivery, and locality preferences.
- Synthetic search sessions with impression, click, and order labels.
- XGBoost ranking model trained on session-level interaction data.
- Ranking evaluation with Precision@10, Recall@10, MAP@10, and NDCG@10.
- Elasticsearch indexing for restaurants, menu items, and users.
- Lexical, synonym, autocomplete, and phonetic candidate search in Elasticsearch.
- Streamlit UI for selecting a user, searching restaurants or dishes, and reranking Elasticsearch candidates with XGBoost.

## Project Structure

```text
food_recommender/
  pipeline.py              # Data generation, feature building, XGBoost training/evaluation
  serving.py               # Elasticsearch indexing/search and live XGBoost reranking helpers
scripts/
  generate_synthetic_data.py
  train_xgboost_model.py
  index_elasticsearch.py
notebooks/
  xgboost_food_recommender.ipynb
tests/
  test_pipeline.py
  test_serving.py
streamlit_app.py
requirements.txt
```

Generated files are intentionally ignored by Git:

- `data/generated/`
- `models/`
- Python caches and notebook checkpoints

## Setup

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The main dependencies are:

- `pandas`
- `numpy`
- `xgboost`
- `elasticsearch`
- `streamlit`
- `jupyter`
- `pytest`

## Generate Synthetic Data

Run:

```bash
python3 scripts/generate_synthetic_data.py
```

This creates:

- `data/generated/restaurants.csv`
- `data/generated/menu_items.csv`
- `data/generated/users.csv`
- `data/generated/interactions.csv`
- `data/generated/generation_summary.json`

Default generation settings:

- 1,500 synthetic users
- 6 sessions per user
- 30 candidate restaurants per session
- 5 click-labeled candidates per session
- about 270,000 interaction rows

You can scale the generated dataset:

```bash
python3 scripts/generate_synthetic_data.py --users 5000 --sessions-per-user 10 --candidates-per-session 40
```

## Train XGBoost

The notebook is kept focused on XGBoost experimentation:

```bash
jupyter notebook notebooks/xgboost_food_recommender.ipynb
```

For the serving app, train and save the model artifact:

```bash
python3 scripts/train_xgboost_model.py
```

This writes:

- `models/xgboost_ranker.json`
- `models/feature_columns.json`
- `models/xgboost_metrics.json`

Recent local metrics on the generated data:

```text
                     precision@10  recall@10    map@10   ndcg@10
xgboost_ranker           0.504500   0.941167  0.915038  0.751304
content_baseline         0.484389   0.904537  0.882458  0.719825
popularity_baseline      0.265000   0.492000  0.478257  0.342726
```

These metrics validate the synthetic pipeline and model wiring. They should not be interpreted as real user behavior.

## Index Data in Elasticsearch

The project expects an existing Elasticsearch instance. By default, scripts connect to:

```bash
http://localhost:9200
```

Optional environment variables:

```bash
export ELASTICSEARCH_URL="http://localhost:9200"
export ELASTICSEARCH_USERNAME=""
export ELASTICSEARCH_PASSWORD=""
export ELASTICSEARCH_API_KEY=""
```

Index generated data:

```bash
python3 scripts/index_elasticsearch.py --reset
```

The script creates:

- `food_restaurants`
- `food_menu_items`
- `food_users`

The restaurant and menu indices use custom analyzers for better candidate retrieval:

- lexical BM25 search over restaurant, cuisine, area, address, and menu fields
- synonym expansion for common food spelling variants such as `paneer/panir` and `biryani/biriyani`
- autocomplete fields using edge n-grams
- phonetic fields using Elasticsearch's `analysis-phonetic` plugin

Install the phonetic plugin before creating the indices:

```bash
/usr/local/opt/elasticsearch-full/bin/elasticsearch-plugin install --batch analysis-phonetic
brew services restart elastic/tap/elasticsearch-full
python3 scripts/index_elasticsearch.py --reset
```

## Run the Streamlit App

After generating data, training the model, and indexing Elasticsearch:

```bash
streamlit run streamlit_app.py
```

The app supports:

- Synthetic user selection in the sidebar.
- Restaurant, cuisine, and dish search.
- City, price band, and veg-only filters.
- Elasticsearch candidate retrieval.
- XGBoost reranking for the selected user.

## Tests

Run the test suite:

```bash
python3 -m pytest
```

The tests cover:

- Synthetic pipeline smoke checks.
- XGBoost score alignment.
- Serving-time feature construction.
- Live candidate reranking behavior.

## Current Limitations

- Menu items and user behavior are synthetic.
- Login is a demo user selector, not real authentication.
- Elasticsearch is used for search and candidate retrieval, while final ranking is done in Python with XGBoost.
- The next major model upgrade should be a deep learning retrieval model, such as a two-tower user-item model with learned embeddings.
