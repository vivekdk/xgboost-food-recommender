from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from food_recommender.serving import (  # noqa: E402
    create_elasticsearch_client,
    index_generated_tables,
    load_generated_tables,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Index generated recommender data into Elasticsearch.")
    parser.add_argument("--data-dir", default="data/generated", help="Directory containing generated CSV files.")
    parser.add_argument("--batch-size", type=int, default=500, help="Elasticsearch bulk indexing batch size.")
    parser.add_argument("--reset", action="store_true", help="Delete and recreate indices before indexing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = ROOT / args.data_dir
    restaurants, menu_items, users = load_generated_tables(data_dir)

    es = create_elasticsearch_client()
    if not es.ping():
        raise RuntimeError("Could not connect to Elasticsearch. Check ELASTICSEARCH_URL and credentials.")

    counts = index_generated_tables(
        es,
        restaurants=restaurants,
        menu_items=menu_items,
        users=users,
        reset=args.reset,
        batch_size=args.batch_size,
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
