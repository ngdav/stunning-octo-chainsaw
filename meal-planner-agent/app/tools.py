"""Native Python ADK tools backed by Google Cloud Firestore.

All reads and writes are strictly scoped to the authenticated session user's
Firestore subcollections (``users/{user_id}/pantry_items``,
``users/{user_id}/recipes``, ``users/{user_id}/meal_plans``). The ``user_id`` is
resolved exclusively from server-side ``ToolContext`` rather than from LLM
arguments to prevent cross-user data access via prompt injection.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
from typing import Any

from google.adk.tools import ToolContext
from google.cloud import firestore

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_USER_ID = "cli-user"
EXPIRING_SOON_DAYS = 3
MAX_BATCH_ITEMS = 50
MAX_INGREDIENTS = 100
MAX_STEPS = 50
MAX_TEXT_LEN = 500

_USER_ID_RE = re.compile(r"^[A-Za-z0-9._@-]{1,128}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_QUANTITY_PREFIX_RE = re.compile(
    r"^\s*(?:\d+(?:[./]\d+)?(?:\s+\d+/\d+)?\s*)?"
    r"(?:(?:cups?|tbsp|tablespoons?|tsp|teaspoons?|oz|ounces?|lbs?|pounds?|"
    r"g|grams?|kg|ml|l|liters?|cloves?|cans?|bunches?|heads?|slices?|"
    r"stalks?|sprigs?|pinch(?:es)?|dash(?:es)?|packages?|pkgs?|bags?|"
    r"jars?|bottles?|blocks?|pieces?|large|medium|small|fresh|dried)\b\.?\s*)*",
    re.IGNORECASE,
)

_firestore_client: Any = None


def get_firestore_client() -> Any:
    """Return a cached Firestore client targeting the configured GCP project."""
    global _firestore_client
    if _firestore_client is None:
        project_id = os.environ.get("GOOGLE_CLOUD_PROJECT") or None
        _firestore_client = firestore.Client(project=project_id)
    return _firestore_client


def set_firestore_client(client: Any) -> None:
    """Override the Firestore client (primarily for deterministic unit tests)."""
    global _firestore_client
    _firestore_client = client


def _resolve_user_id(tool_context: ToolContext) -> str:
    """Extract and strictly validate the authenticated user_id from ToolContext."""
    raw_user_id: str | None = None

    invocation_ctx = getattr(tool_context, "_invocation_context", None)
    session = getattr(invocation_ctx, "session", None) if invocation_ctx else None
    if session is not None and getattr(session, "user_id", None):
        raw_user_id = str(session.user_id)
    elif getattr(tool_context, "state", None) and tool_context.state.get("user_id"):
        raw_user_id = str(tool_context.state["user_id"])
    else:
        raw_user_id = DEFAULT_LOCAL_USER_ID

    raw_user_id = raw_user_id.strip()
    if (
        not raw_user_id
        or ".." in raw_user_id
        or "/" in raw_user_id
        or "\\" in raw_user_id
        or not _USER_ID_RE.match(raw_user_id)
    ):
        raise ValueError("Invalid authenticated user identifier.")
    return raw_user_id


def _user_collection(user_id: str, collection_name: str) -> Any:
    """Return a Firestore subcollection reference scoped strictly to user_id."""
    client = get_firestore_client()
    return client.collection("users").document(user_id).collection(collection_name)


def _slugify_doc_id(text: str) -> str:
    """Normalize an item or recipe name into a safe Firestore document ID."""
    slug = _SLUG_RE.sub("-", text.strip().lower()).strip("-")[:80]
    if not slug or slug in (".", ".."):
        raise ValueError("Name must contain at least one alphanumeric character.")
    return slug


def _parse_iso_date(date_str: str) -> datetime.date | None:
    """Parse an ISO YYYY-MM-DD date string; return None if blank."""
    cleaned = (date_str or "").strip()
    if not cleaned:
        return None
    if not _ISO_DATE_RE.match(cleaned):
        raise ValueError("Date must use YYYY-MM-DD format.")
    return datetime.date.fromisoformat(cleaned)


def _normalize_ingredient_name(raw: str) -> str:
    """Normalize an ingredient string for deterministic pantry matching."""
    cleaned = raw.split(",")[0].strip().lower()
    cleaned = re.sub(r"\([^)]*\)", "", cleaned).strip()
    stripped = _QUANTITY_PREFIX_RE.sub("", cleaned).strip()
    candidate = stripped or cleaned
    candidate = re.sub(r"\s+", " ", candidate)
    return candidate


def _ingredient_matches_pantry(required_norm: str, pantry_norms: set[str]) -> bool:
    """Return True if a normalized required ingredient matches a pantry item."""
    if not required_norm:
        return False
    if required_norm in pantry_norms:
        return True
    singular = required_norm[:-1] if required_norm.endswith("s") else required_norm
    for item in pantry_norms:
        item_singular = item[:-1] if item.endswith("s") else item
        if (
            singular == item_singular
            or item in required_norm
            or required_norm in item
        ):
            return True
    return False


def get_pantry_inventory(
    include_expired: bool,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Lists ingredients currently in the user's pantry and flags items expiring soon.

    Always call this tool before claiming an ingredient is in the user's pantry or
    when suggesting recipes using ingredients on hand.

    Args:
        include_expired: Set to True to include expired items in the response, or
            False to return only usable non-expired items.

    Returns:
        A dictionary containing status, active pantry items, items expiring within
        3 days, and (if requested) expired items.
    """
    try:
        user_id = _resolve_user_id(tool_context)
        docs = _user_collection(user_id, "pantry_items").stream()
        today = datetime.date.today()

        active_items: list[dict[str, Any]] = []
        expiring_soon: list[dict[str, Any]] = []
        expired_items: list[dict[str, Any]] = []

        for doc in docs:
            data = doc.to_dict() or {}
            item = {
                "id": doc.id,
                "name": str(data.get("name", doc.id)),
                "quantity": data.get("quantity", 0),
                "unit": str(data.get("unit", "")),
                "category": str(data.get("category", "other")),
                "expires_on": str(data.get("expires_on", "")),
            }
            exp_date_str = item["expires_on"]
            days_remaining: int | None = None
            if exp_date_str and _ISO_DATE_RE.match(exp_date_str):
                try:
                    days_remaining = (
                        datetime.date.fromisoformat(exp_date_str) - today
                    ).days
                except ValueError:
                    days_remaining = None
            item["days_until_expiry"] = days_remaining

            if days_remaining is not None and days_remaining < 0:
                expired_items.append(item)
            else:
                active_items.append(item)
                if days_remaining is not None and days_remaining <= EXPIRING_SOON_DAYS:
                    expiring_soon.append(item)

        active_items.sort(
            key=lambda x: (
                x["days_until_expiry"] is None,
                x["days_until_expiry"] if x["days_until_expiry"] is not None else 9999,
                x["name"].lower(),
            )
        )
        expiring_soon.sort(key=lambda x: x["days_until_expiry"] or 0)

        result: dict[str, Any] = {
            "status": "success",
            "item_count": len(active_items),
            "items": active_items,
            "expiring_soon": expiring_soon,
        }
        if include_expired:
            result["expired_items"] = expired_items
        return result
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception:
        logger.exception("Failed to read pantry inventory from Firestore")
        return {
            "status": "error",
            "message": "Unable to read pantry inventory right now.",
        }


def update_pantry_items(
    items: list[dict[str, Any]],
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Adds, updates, or removes ingredients in the user's pantry inventory.

    Args:
        items: A list of item update dictionaries. Each dictionary should include
            'name' (str) and optionally 'quantity' (number), 'unit' (str),
            'category' (str), 'expires_on' (YYYY-MM-DD str or empty string), and
            'remove' (bool; set True or quantity <= 0 to remove the item).

    Returns:
        A dictionary summarizing which items were saved and which were removed.
    """
    try:
        user_id = _resolve_user_id(tool_context)
        if not isinstance(items, list) or not items:
            return {
                "status": "error",
                "message": "Provide at least one pantry item to update.",
            }
        if len(items) > MAX_BATCH_ITEMS:
            return {
                "status": "error",
                "message": f"Too many items in one update (max {MAX_BATCH_ITEMS}).",
            }

        col = _user_collection(user_id, "pantry_items")
        updated: list[str] = []
        removed: list[str] = []

        for entry in items:
            if not isinstance(entry, dict):
                return {"status": "error", "message": "Each item must be an object."}
            name = str(entry.get("name", "")).strip()
            if not name or len(name) > MAX_TEXT_LEN:
                return {
                    "status": "error",
                    "message": "Each item must have a valid non-empty name.",
                }
            doc_id = _slugify_doc_id(name)
            remove_flag = bool(entry.get("remove", False))
            raw_qty = entry.get("quantity", 1)
            try:
                quantity = float(raw_qty)
            except (TypeError, ValueError):
                return {
                    "status": "error",
                    "message": f"Invalid numeric quantity for '{name}'.",
                }

            if remove_flag or quantity <= 0:
                col.document(doc_id).delete()
                removed.append(name)
                continue

            expires_on_raw = str(entry.get("expires_on", "")).strip()
            parsed_date = _parse_iso_date(expires_on_raw)
            expires_on = parsed_date.isoformat() if parsed_date else ""

            payload = {
                "name": name,
                "quantity": int(quantity) if quantity.is_integer() else quantity,
                "unit": str(entry.get("unit", "")).strip()[:64],
                "category": str(entry.get("category", "other")).strip().lower()[:64]
                or "other",
                "expires_on": expires_on,
                "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
            }
            col.document(doc_id).set(payload, merge=True)
            updated.append(name)

        return {
            "status": "success",
            "updated": updated,
            "removed": removed,
        }
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception:
        logger.exception("Failed to update pantry items in Firestore")
        return {
            "status": "error",
            "message": "Unable to update pantry items right now.",
        }


def search_saved_recipes(
    query: str,
    dietary_tag: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Searches the user's saved recipes by keyword, ingredient, or dietary tag.

    Args:
        query: Keyword or ingredient to match against recipe titles and ingredients.
            Pass an empty string "" to return all saved recipes.
        dietary_tag: Optional dietary label to filter by (e.g., "vegetarian",
            "gluten-free", "peanut-free"). Pass an empty string "" for no tag filter.

    Returns:
        A dictionary containing status, match count, and matching saved recipes.
    """
    try:
        user_id = _resolve_user_id(tool_context)
        q_norm = query.strip().lower()[:MAX_TEXT_LEN]
        tag_norm = dietary_tag.strip().lower()[:64]

        docs = _user_collection(user_id, "recipes").stream()
        matches: list[dict[str, Any]] = []

        for doc in docs:
            data = doc.to_dict() or {}
            title = str(data.get("title", doc.id))
            ingredients = [str(i) for i in data.get("ingredients", [])]
            tags = [str(t).lower() for t in data.get("dietary_tags", [])]

            if tag_norm and tag_norm not in tags:
                continue

            if q_norm:
                haystack = " ".join([title.lower(), *map(str.lower, ingredients), *tags])
                if q_norm not in haystack:
                    continue

            matches.append(
                {
                    "id": doc.id,
                    "title": title,
                    "servings": data.get("servings", 2),
                    "prep_minutes": data.get("prep_minutes", 0),
                    "cook_minutes": data.get("cook_minutes", 0),
                    "ingredients": ingredients,
                    "steps": [str(s) for s in data.get("steps", [])],
                    "dietary_tags": tags,
                }
            )

        matches.sort(key=lambda r: r["title"].lower())
        return {
            "status": "success",
            "count": len(matches),
            "recipes": matches,
        }
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception:
        logger.exception("Failed to search saved recipes in Firestore")
        return {
            "status": "error",
            "message": "Unable to search saved recipes right now.",
        }


def save_recipe(
    title: str,
    servings: int,
    prep_minutes: int,
    cook_minutes: int,
    ingredients: list[str],
    steps: list[str],
    dietary_tags: list[str],
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Saves a generated or user-provided recipe to the user's recipe collection.

    Args:
        title: Descriptive title of the recipe.
        servings: Number of servings the recipe yields.
        prep_minutes: Active preparation time in minutes.
        cook_minutes: Cooking time in minutes.
        ingredients: List of ingredient strings with quantities (e.g., "1 lb chicken thighs").
        steps: Ordered list of step-by-step cooking instructions.
        dietary_tags: List of lowercase tags (e.g., ["vegetarian", "peanut-free", "30-minute"]).

    Returns:
        A dictionary containing status, saved recipe ID, and title.
    """
    try:
        user_id = _resolve_user_id(tool_context)
        cleaned_title = title.strip()
        if not cleaned_title or len(cleaned_title) > MAX_TEXT_LEN:
            return {"status": "error", "message": "Recipe title is invalid."}
        if servings <= 0 or prep_minutes < 0 or cook_minutes < 0:
            return {
                "status": "error",
                "message": "Servings must be positive and times must be non-negative.",
            }
        if not ingredients or len(ingredients) > MAX_INGREDIENTS:
            return {
                "status": "error",
                "message": f"Provide between 1 and {MAX_INGREDIENTS} ingredients.",
            }
        if not steps or len(steps) > MAX_STEPS:
            return {
                "status": "error",
                "message": f"Provide between 1 and {MAX_STEPS} steps.",
            }

        doc_id = _slugify_doc_id(cleaned_title)
        payload = {
            "title": cleaned_title,
            "servings": int(servings),
            "prep_minutes": int(prep_minutes),
            "cook_minutes": int(cook_minutes),
            "ingredients": [str(i).strip()[:MAX_TEXT_LEN] for i in ingredients if str(i).strip()],
            "steps": [str(s).strip()[:MAX_TEXT_LEN] for s in steps if str(s).strip()],
            "dietary_tags": sorted(
                {str(t).strip().lower()[:64] for t in dietary_tags if str(t).strip()}
            ),
            "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
        }
        _user_collection(user_id, "recipes").document(doc_id).set(payload)

        return {
            "status": "success",
            "recipe_id": doc_id,
            "title": cleaned_title,
        }
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception:
        logger.exception("Failed to save recipe to Firestore")
        return {"status": "error", "message": "Unable to save recipe right now."}


def save_meal_plan(
    week_start: str,
    meals: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Saves a multi-day meal plan for a given week starting date.

    Args:
        week_start: ISO start date of the meal plan in YYYY-MM-DD format (e.g., "2026-12-07").
        meals: Dictionary mapping day names (e.g., "Monday", "Tuesday") to meal slots
            (e.g., {"dinner": {"title": "Lemon Chicken", "ingredients": ["chicken thighs", "lemon"]}}).

    Returns:
        A dictionary containing status, week_start key, and saved day count.
    """
    try:
        user_id = _resolve_user_id(tool_context)
        parsed = _parse_iso_date(week_start)
        if parsed is None:
            return {
                "status": "error",
                "message": "week_start is required in YYYY-MM-DD format.",
            }
        if not isinstance(meals, dict) or not meals:
            return {
                "status": "error",
                "message": "meals must be a non-empty object keyed by day.",
            }
        if len(meals) > 14:
            return {
                "status": "error",
                "message": "Meal plan cannot exceed 14 days per document.",
            }

        week_key = parsed.isoformat()
        payload = {
            "week_start": week_key,
            "meals": meals,
            "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
        }
        _user_collection(user_id, "meal_plans").document(week_key).set(payload)

        return {
            "status": "success",
            "week_start": week_key,
            "days_planned": len(meals),
        }
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception:
        logger.exception("Failed to save meal plan to Firestore")
        return {"status": "error", "message": "Unable to save meal plan right now."}


def get_meal_plan(
    week_start: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Retrieves a saved meal plan for the specified week starting date.

    Args:
        week_start: ISO start date of the meal plan in YYYY-MM-DD format (e.g., "2026-12-07").

    Returns:
        A dictionary containing status and the saved meal plan, or a not_found status.
    """
    try:
        user_id = _resolve_user_id(tool_context)
        parsed = _parse_iso_date(week_start)
        if parsed is None:
            return {
                "status": "error",
                "message": "week_start is required in YYYY-MM-DD format.",
            }
        week_key = parsed.isoformat()
        doc = _user_collection(user_id, "meal_plans").document(week_key).get()
        if not doc.exists:
            return {
                "status": "not_found",
                "week_start": week_key,
                "message": f"No saved meal plan found for week starting {week_key}.",
            }
        data = doc.to_dict() or {}
        return {
            "status": "success",
            "week_start": week_key,
            "meals": data.get("meals", {}),
            "updated_at": data.get("updated_at", ""),
        }
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception:
        logger.exception("Failed to retrieve meal plan from Firestore")
        return {
            "status": "error",
            "message": "Unable to retrieve meal plan right now.",
        }


def _extract_ingredients_from_meals(meals: Any) -> list[str]:
    """Recursively extract ingredient strings from a structured meals dict."""
    found: list[str] = []
    if isinstance(meals, dict):
        if "ingredients" in meals and isinstance(meals["ingredients"], list):
            for ing in meals["ingredients"]:
                if isinstance(ing, str) and ing.strip():
                    found.append(ing.strip())
                elif isinstance(ing, dict) and ing.get("name"):
                    qty = ing.get("quantity", "")
                    unit = ing.get("unit", "")
                    prefix = f"{qty} {unit}".strip()
                    found.append(f"{prefix} {ing['name']}".strip())
        for key, value in meals.items():
            if key != "ingredients":
                found.extend(_extract_ingredients_from_meals(value))
    elif isinstance(meals, list):
        for item in meals:
            found.extend(_extract_ingredients_from_meals(item))
    return found


def generate_shopping_list(
    week_start: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Deterministically builds a shopping list by diffing a saved meal plan against pantry inventory.

    Only non-expired pantry items count as already on hand.

    Args:
        week_start: ISO start date of the saved meal plan in YYYY-MM-DD format.

    Returns:
        A dictionary containing 'to_buy' items, 'already_on_hand' items, and counts.
    """
    try:
        user_id = _resolve_user_id(tool_context)
        parsed = _parse_iso_date(week_start)
        if parsed is None:
            return {
                "status": "error",
                "message": "week_start is required in YYYY-MM-DD format.",
            }
        week_key = parsed.isoformat()

        plan_doc = _user_collection(user_id, "meal_plans").document(week_key).get()
        if not plan_doc.exists:
            return {
                "status": "not_found",
                "week_start": week_key,
                "message": f"No saved meal plan found for week starting {week_key}. Save a meal plan first.",
            }

        plan_data = plan_doc.to_dict() or {}
        raw_ingredients = _extract_ingredients_from_meals(plan_data.get("meals", {}))

        today = datetime.date.today()
        pantry_norms: set[str] = set()
        for doc in _user_collection(user_id, "pantry_items").stream():
            pdata = doc.to_dict() or {}
            exp_str = str(pdata.get("expires_on", "")).strip()
            if exp_str and _ISO_DATE_RE.match(exp_str):
                try:
                    if datetime.date.fromisoformat(exp_str) < today:
                        continue
                except ValueError:
                    pass
            pname = str(pdata.get("name", doc.id)).strip()
            if pname:
                pantry_norms.add(_normalize_ingredient_name(pname))

        to_buy_map: dict[str, list[str]] = {}
        on_hand_map: dict[str, list[str]] = {}

        for raw in raw_ingredients:
            norm = _normalize_ingredient_name(raw)
            if not norm:
                continue
            target = (
                on_hand_map
                if _ingredient_matches_pantry(norm, pantry_norms)
                else to_buy_map
            )
            target.setdefault(norm, [])
            if raw not in target[norm]:
                target[norm].append(raw)

        to_buy = [
            {"ingredient": key, "needed_for": vals}
            for key, vals in sorted(to_buy_map.items())
        ]
        already_on_hand = [
            {"ingredient": key, "used_in": vals}
            for key, vals in sorted(on_hand_map.items())
        ]

        return {
            "status": "success",
            "week_start": week_key,
            "to_buy_count": len(to_buy),
            "to_buy": to_buy,
            "already_on_hand": already_on_hand,
        }
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception:
        logger.exception("Failed to generate shopping list from Firestore")
        return {
            "status": "error",
            "message": "Unable to generate shopping list right now.",
        }
