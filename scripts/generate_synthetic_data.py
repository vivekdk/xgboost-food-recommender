from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from food_recommender.pipeline import (  # noqa: E402
    generate_interactions,
    generate_menu_items,
    generate_users,
    load_restaurants,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic menu, user, and search/click/order data for the food recommender."
    )
    parser.add_argument("--input", default="swiggy/swiggy.csv", help="Source Swiggy restaurant CSV.")
    parser.add_argument("--output-dir", default="data/generated", help="Directory for generated CSV files.")
    parser.add_argument("--users", type=int, default=1500, help="Synthetic user count.")
    parser.add_argument("--sessions-per-user", type=int, default=6, help="Search sessions per synthetic user.")
    parser.add_argument("--candidates-per-session", type=int, default=30, help="Candidate restaurants per session.")
    parser.add_argument("--clicks-per-session", type=int, default=5, help="Click-labeled candidates per session.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible data generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = ROOT / args.input
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    restaurants = load_restaurants(input_path)
    menu_items = generate_menu_items(restaurants, random_state=args.seed)
    users = generate_users(restaurants, n_users=args.users, random_state=args.seed)
    interactions = generate_interactions(
        restaurants,
        menu_items,
        users,
        sessions_per_user=args.sessions_per_user,
        candidates_per_session=args.candidates_per_session,
        clicks_per_session=args.clicks_per_session,
        random_state=args.seed,
    )

    restaurants_for_csv = restaurants.copy()
    restaurants_for_csv["cuisine_list"] = restaurants_for_csv["cuisine_list"].apply(json.dumps)

    users_for_csv = users.copy()
    users_for_csv["preferred_cuisines"] = users_for_csv["preferred_cuisines"].apply(json.dumps)

    restaurants_for_csv.to_csv(output_dir / "restaurants.csv", index=False)
    menu_items.to_csv(output_dir / "menu_items.csv", index=False)
    users_for_csv.to_csv(output_dir / "users.csv", index=False)
    interactions.to_csv(output_dir / "interactions.csv", index=False)

    summary = {
        "restaurants": len(restaurants),
        "menu_items": len(menu_items),
        "users": len(users),
        "sessions": interactions["session_id"].nunique(),
        "interaction_rows": len(interactions),
        "events": interactions["event_type"].value_counts().to_dict(),
    }
    (output_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
