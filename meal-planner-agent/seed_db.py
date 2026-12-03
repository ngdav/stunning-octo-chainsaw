"""Seed Cloud Firestore with sample pantry items and starter recipes (Part 2).

Usage:
    uv run python seed_db.py
    uv run python seed_db.py --project YOUR_GCP_PROJECT_ID --user-id cli-user
"""

from __future__ import annotations

import argparse
import datetime
import logging
import os

from dotenv import load_dotenv
from google.cloud import firestore

from app.app_utils.structured_logging import configure_structured_logging, log_event

logger = logging.getLogger("app.seed_db")
DEFAULT_USER_IDS = ("cli-user", "user", "eval-cli-user")


def build_seed_pantry(today: datetime.date) -> dict[str, dict]:
    """Return realistic sample pantry items with dates relative to today."""
    return {
        "chicken-thighs": {
            "name": "chicken thighs",
            "quantity": 2,
            "unit": "lbs",
            "category": "protein",
            "expires_on": (today + datetime.timedelta(days=2)).isoformat(),
        },
        "baby-spinach": {
            "name": "baby spinach",
            "quantity": 1,
            "unit": "bag",
            "category": "produce",
            "expires_on": (today + datetime.timedelta(days=1)).isoformat(),
        },
        "cherry-tomatoes": {
            "name": "cherry tomatoes",
            "quantity": 1,
            "unit": "pint",
            "category": "produce",
            "expires_on": (today + datetime.timedelta(days=3)).isoformat(),
        },
        "feta-cheese": {
            "name": "feta cheese",
            "quantity": 4,
            "unit": "oz",
            "category": "dairy",
            "expires_on": (today + datetime.timedelta(days=10)).isoformat(),
        },
        "lemons": {
            "name": "lemons",
            "quantity": 3,
            "unit": "pieces",
            "category": "produce",
            "expires_on": (today + datetime.timedelta(days=7)).isoformat(),
        },
        "garlic": {
            "name": "garlic",
            "quantity": 1,
            "unit": "head",
            "category": "produce",
            "expires_on": (today + datetime.timedelta(days=14)).isoformat(),
        },
        "olive-oil": {
            "name": "olive oil",
            "quantity": 1,
            "unit": "bottle",
            "category": "pantry",
            "expires_on": "",
        },
        "chickpeas": {
            "name": "chickpeas",
            "quantity": 2,
            "unit": "cans",
            "category": "pantry",
            "expires_on": "",
        },
        "jasmine-rice": {
            "name": "jasmine rice",
            "quantity": 2,
            "unit": "lbs",
            "category": "grains",
            "expires_on": "",
        },
        "eggs": {
            "name": "eggs",
            "quantity": 6,
            "unit": "pieces",
            "category": "protein",
            "expires_on": (today + datetime.timedelta(days=9)).isoformat(),
        },
        "penne-pasta": {
            "name": "penne pasta",
            "quantity": 1,
            "unit": "box",
            "category": "grains",
            "expires_on": "",
        },
    }


def build_seed_recipes() -> dict[str, dict]:
    """Return starter recipes for search_saved_recipes testing."""
    return {
        "lemon-garlic-chickpea-skillet": {
            "title": "Lemon Garlic Chickpea & Spinach Skillet",
            "servings": 2,
            "prep_minutes": 10,
            "cook_minutes": 15,
            "ingredients": [
                "1 can chickpeas, drained and rinsed",
                "3 cups baby spinach",
                "3 cloves garlic, minced",
                "1 lemon, zested and juiced",
                "2 tbsp olive oil",
                "2 oz feta cheese, crumbled",
            ],
            "steps": [
                "Heat olive oil in a large skillet over medium heat.",
                "Saute minced garlic for 30 seconds until fragrant.",
                "Add chickpeas and cook for 6-8 minutes until lightly crisp.",
                "Stir in baby spinach and lemon juice until spinach wilts (2 minutes).",
                "Remove from heat, top with lemon zest and crumbled feta, and serve.",
            ],
            "dietary_tags": ["vegetarian", "gluten-free", "peanut-free", "30-minute"],
        },
        "garlic-herb-chicken-rice-bowl": {
            "title": "Garlic Herb Chicken & Tomato Rice Bowl",
            "servings": 4,
            "prep_minutes": 10,
            "cook_minutes": 25,
            "ingredients": [
                "1.5 lbs chicken thighs",
                "1 cup jasmine rice",
                "1 pint cherry tomatoes",
                "3 cloves garlic, minced",
                "1 lemon",
                "2 tbsp olive oil",
            ],
            "steps": [
                "Cook jasmine rice according to package instructions.",
                "Season chicken thighs with olive oil, garlic, salt, pepper, and lemon zest.",
                "Sear chicken thighs in a skillet until internal temperature reaches 165°F (74°C).",
                "Blister cherry tomatoes in the same skillet for 3-4 minutes with a squeeze of lemon.",
                "Slice chicken and serve over rice with blistered tomatoes.",
            ],
            "dietary_tags": ["gluten-free", "dairy-free", "peanut-free", "high-protein"],
        },
    }


def seed_firestore(project_id: str, user_ids: tuple[str, ...]) -> None:
    """Seed pantry_items and recipes subcollections for each target user_id."""
    db = firestore.Client(project=project_id)
    today = datetime.date.today()
    now_iso = datetime.datetime.now(datetime.UTC).isoformat()

    pantry = build_seed_pantry(today)
    recipes = build_seed_recipes()

    for user_id in user_ids:
        user_ref = db.collection("users").document(user_id)
        for doc_id, data in pantry.items():
            user_ref.collection("pantry_items").document(doc_id).set(
                {**data, "updated_at": now_iso}
            )
        for doc_id, data in recipes.items():
            user_ref.collection("recipes").document(doc_id).set(
                {**data, "updated_at": now_iso}
            )
        log_event(
            logger,
            "firestore_seeded",
            "Seeded Firestore pantry items and starter recipes.",
            user_id=user_id,
            pantry_count=len(pantry),
            recipe_count=len(recipes),
        )


def main() -> None:
    load_dotenv()
    configure_structured_logging()
    parser = argparse.ArgumentParser(description="Seed Meal Planner Firestore data.")
    parser.add_argument(
        "--project",
        default=os.environ.get("GOOGLE_CLOUD_PROJECT"),
        help="GCP project ID hosting Firestore (defaults to GOOGLE_CLOUD_PROJECT).",
    )
    parser.add_argument(
        "--user-id",
        action="append",
        dest="user_ids",
        help="Target user_id to seed (repeatable). Defaults to cli-user, user, and eval-cli-user.",
    )
    args = parser.parse_args()
    if not args.project:
        raise SystemExit(
            "GCP project ID is required: set GOOGLE_CLOUD_PROJECT in .env or pass --project."
        )
    targets = tuple(args.user_ids) if args.user_ids else DEFAULT_USER_IDS
    seed_firestore(project_id=args.project, user_ids=targets)


if __name__ == "__main__":
    main()
