"""Native Python ADK tools backed by Google Cloud Firestore.

Features:
- Strict Pydantic v2 input/output JSON schemas (`app/schemas.py`).
- Guided error responses with machine-readable `error_code` and `recovery_hint`.
- Server-side `user_id` scoping from `ToolContext` (prevents cross-user access).
- OpenTelemetry custom spans around Firestore operations.
- Conditional Human-in-the-Loop confirmation predicate (`needs_pantry_confirmation`)
  and explicit destructive tool (`delete_meal_plan`) for ADK `FunctionTool`.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
from typing import Any

from google.adk.tools import ToolContext
from google.auth.transport import _mtls_helper, mtls
from google.cloud import firestore
from google.cloud.firestore_v1.services.firestore import (
    client as firestore_gapic_client,
)
from opentelemetry import trace
from pydantic import ValidationError

from app.app_utils.structured_logging import log_event
from app.schemas import (
    MealEntry,
    MealPlanDeleteResponse,
    MealPlanResponse,
    MealPlanSaveResponse,
    PantryInventoryResponse,
    PantryItemRecord,
    PantryItemUpdate,
    PantryUpdateResponse,
    RecipeRecord,
    RecipeSaveResponse,
    RecipeSearchResponse,
    ShoppingListEntry,
    ShoppingListResponse,
    ToolErrorResponse,
)

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

DEFAULT_LOCAL_USER_ID = "cli-user"
EXPIRING_SOON_DAYS = 3
MAX_BATCH_ITEMS = 50
HITL_BULK_THRESHOLD = 5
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


def _should_use_mtls_firestore() -> bool:
    """Return True when Agent Identity or workload mTLS certificates are active."""
    if os.environ.get("FIRESTORE_EMULATOR_HOST"):
        return False
    use_mtls = os.environ.get("GOOGLE_API_USE_MTLS_ENDPOINT", "auto").strip().lower()
    if use_mtls == "always":
        return True
    if use_mtls == "never":
        return False
    try:
        return bool(
            _mtls_helper.check_use_client_cert()
            and mtls.has_default_client_cert_source()
        )
    except Exception:
        return False


def get_firestore_client() -> Any:
    """Return a cached Firestore client targeting the configured GCP project.

    The high-level `google-cloud-firestore` client builds a raw gRPC channel to
    `firestore.googleapis.com` without `ssl_credentials`, which causes `401
    Unauthenticated` under Agent Identity's mTLS-bound SPIFFE tokens. When mTLS
    client certificates are active, we attach the GAPIC `FirestoreClient`
    directly so AIP-4114 auto-mTLS (`firestore.mtls.googleapis.com` + client
    cert) is honored seamlessly.
    """
    global _firestore_client
    if _firestore_client is None:
        # Agent Runtime sets GOOGLE_CLOUD_PROJECT to the numeric project number,
        # whereas Cloud Firestore database paths require the string project ID.
        project_id = (
            os.environ.get("FIRESTORE_PROJECT_ID")
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or None
        )
        client = firestore.Client(project=project_id)
        if _should_use_mtls_firestore():
            gapic = firestore_gapic_client.FirestoreClient(
                credentials=client._credentials,
                client_options=client._client_options,
            )
            client._firestore_api_internal = gapic
            log_event(
                logger,
                "firestore_mtls_init",
                "Attached mTLS-enabled GAPIC transport to Firestore client.",
                endpoint=getattr(gapic, "api_endpoint", "firestore.mtls.googleapis.com"),
            )
        _firestore_client = client
    return _firestore_client


def set_firestore_client(client: Any) -> None:
    """Override the Firestore client (for deterministic offline unit tests)."""
    global _firestore_client
    _firestore_client = client


def _tool_error(
    error_code: str, message: str, recovery_hint: str
) -> dict[str, Any]:
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_hint=recovery_hint,
    ).model_dump(mode="json")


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
        raise ValueError("Date must use ISO YYYY-MM-DD format (e.g., '2026-12-07').")
    return datetime.date.fromisoformat(cleaned)


def _normalize_ingredient_name(raw: str) -> str:
    """Normalize an ingredient string for deterministic pantry matching."""
    cleaned = raw.split(",")[0].strip().lower()
    cleaned = re.sub(r"\([^)]*\)", "", cleaned).strip()
    stripped = _QUANTITY_PREFIX_RE.sub("", cleaned).strip()
    candidate = stripped or cleaned
    return re.sub(r"\s+", " ", candidate)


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


def needs_pantry_confirmation(items: list[Any], **kwargs: Any) -> bool:
    """HITL confirmation predicate for `update_pantry_items`.

    Requires explicit human confirmation before deleting pantry items
    (remove=True or quantity <= 0) or applying bulk edits (>= 5 items).
    """
    del kwargs
    if not isinstance(items, list):
        return False
    if len(items) >= HITL_BULK_THRESHOLD:
        return True
    for entry in items:
        if isinstance(entry, PantryItemUpdate):
            if entry.remove or entry.quantity <= 0:
                return True
        elif isinstance(entry, dict):
            if bool(entry.get("remove", False)):
                return True
            try:
                if float(entry.get("quantity", 1)) <= 0:
                    return True
            except (TypeError, ValueError):
                continue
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
        Structured PantryInventoryResponse containing active items, items expiring
        within 3 days, and optionally expired items.
    """
    with tracer.start_as_current_span("tool.get_pantry_inventory") as span:
        span.set_attribute("firestore.collection", "pantry_items")
        span.set_attribute("tool.include_expired", bool(include_expired))
        try:
            user_id = _resolve_user_id(tool_context)
            docs = _user_collection(user_id, "pantry_items").stream()
            today = datetime.date.today()

            active_items: list[PantryItemRecord] = []
            expiring_soon: list[PantryItemRecord] = []
            expired_items: list[PantryItemRecord] = []

            for doc in docs:
                data = doc.to_dict() or {}
                exp_date_str = str(data.get("expires_on", ""))
                days_remaining: int | None = None
                if exp_date_str and _ISO_DATE_RE.match(exp_date_str):
                    try:
                        days_remaining = (
                            datetime.date.fromisoformat(exp_date_str) - today
                        ).days
                    except ValueError:
                        days_remaining = None

                record = PantryItemRecord(
                    id=doc.id,
                    name=str(data.get("name", doc.id)),
                    quantity=data.get("quantity", 0),
                    unit=str(data.get("unit", "")),
                    category=str(data.get("category", "other")),
                    expires_on=exp_date_str,
                    days_until_expiry=days_remaining,
                )
                if days_remaining is not None and days_remaining < 0:
                    expired_items.append(record)
                else:
                    active_items.append(record)
                    if (
                        days_remaining is not None
                        and days_remaining <= EXPIRING_SOON_DAYS
                    ):
                        expiring_soon.append(record)

            active_items.sort(
                key=lambda x: (
                    x.days_until_expiry is None,
                    x.days_until_expiry if x.days_until_expiry is not None else 9999,
                    x.name.lower(),
                )
            )
            expiring_soon.sort(key=lambda x: x.days_until_expiry or 0)

            span.set_attribute("tool.item_count", len(active_items))
            span.set_attribute("tool.status", "success")
            response = PantryInventoryResponse(
                item_count=len(active_items),
                items=active_items,
                expiring_soon=expiring_soon,
                expired_items=expired_items if include_expired else None,
            )
            return response.model_dump(mode="json", exclude_none=True)
        except ValueError as exc:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "INVALID_USER_CONTEXT",
                str(exc),
                "Ask the user to list their available ingredients directly instead of querying pantry storage.",
            )
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_event(
                logger,
                "firestore_error",
                "Failed to read pantry inventory.",
                level=logging.ERROR,
                tool_name="get_pantry_inventory",
                error_type=type(exc).__name__,
            )
            return _tool_error(
                "FIRESTORE_UNAVAILABLE",
                "Unable to read pantry inventory right now.",
                "Apologize briefly and ask the user to share the ingredients they have on hand so you can still create a recipe.",
            )


def update_pantry_items(
    items: list[PantryItemUpdate],
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Adds, updates, or removes ingredients in the user's pantry inventory.

    Destructive removals (remove=True or quantity <= 0) and bulk edits (>= 5 items)
    require human confirmation via ADK HITL hooks before executing.

    Args:
        items: List of strictly typed PantryItemUpdate objects containing name,
            quantity, unit, category, expires_on (YYYY-MM-DD or ""), and remove flag.

    Returns:
        Structured PantryUpdateResponse listing updated and removed item names.
    """
    with tracer.start_as_current_span("tool.update_pantry_items") as span:
        span.set_attribute("firestore.collection", "pantry_items")
        try:
            user_id = _resolve_user_id(tool_context)
            if not isinstance(items, list) or not items:
                return _tool_error(
                    "EMPTY_BATCH",
                    "Provide at least one pantry item to update.",
                    "Ask the user which ingredients they want to add, update, or remove, then retry with at least one PantryItemUpdate entry.",
                )
            if len(items) > MAX_BATCH_ITEMS:
                return _tool_error(
                    "BATCH_LIMIT_EXCEEDED",
                    f"Too many items in one update (max {MAX_BATCH_ITEMS}).",
                    f"Split the pantry updates into batches of {MAX_BATCH_ITEMS} or fewer items and call update_pantry_items per batch.",
                )

            validated_items: list[PantryItemUpdate] = []
            for entry in items:
                validated_items.append(
                    entry
                    if isinstance(entry, PantryItemUpdate)
                    else PantryItemUpdate.model_validate(entry)
                )

            col = _user_collection(user_id, "pantry_items")
            updated: list[str] = []
            removed: list[str] = []

            for item in validated_items:
                doc_id = _slugify_doc_id(item.name)
                if item.remove or item.quantity <= 0:
                    col.document(doc_id).delete()
                    removed.append(item.name)
                    continue

                parsed_date = _parse_iso_date(item.expires_on)
                expires_on = parsed_date.isoformat() if parsed_date else ""
                qty_val: int | float = (
                    int(item.quantity) if float(item.quantity).is_integer() else item.quantity
                )
                payload = {
                    "name": item.name.strip(),
                    "quantity": qty_val,
                    "unit": item.unit.strip()[:64],
                    "category": item.category.strip().lower()[:64] or "other",
                    "expires_on": expires_on,
                    "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
                }
                col.document(doc_id).set(payload, merge=True)
                updated.append(item.name.strip())

            span.set_attribute("tool.updated_count", len(updated))
            span.set_attribute("tool.removed_count", len(removed))
            span.set_attribute("tool.status", "success")
            return PantryUpdateResponse(
                updated=updated, removed=removed
            ).model_dump(mode="json")
        except ValidationError:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "SCHEMA_VALIDATION_ERROR",
                "One or more pantry item entries did not match the required PantryItemUpdate schema.",
                "Ensure every entry includes name (str), quantity (number), unit (str), category (str), expires_on (YYYY-MM-DD or ''), and remove (bool), then retry.",
            )
        except ValueError as exc:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "INVALID_INPUT",
                str(exc),
                "Verify item names contain alphanumeric characters and expires_on uses ISO YYYY-MM-DD format (or empty string ''), then retry.",
            )
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_event(
                logger,
                "firestore_error",
                "Failed to update pantry items.",
                level=logging.ERROR,
                tool_name="update_pantry_items",
                error_type=type(exc).__name__,
            )
            return _tool_error(
                "FIRESTORE_UNAVAILABLE",
                "Unable to update pantry items right now.",
                "Inform the user that pantry storage is temporarily unavailable and confirm you can still use their stated ingredients for recipe suggestions in this session.",
            )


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
        Structured RecipeSearchResponse with match count and RecipeRecord list.
    """
    with tracer.start_as_current_span("tool.search_saved_recipes") as span:
        span.set_attribute("firestore.collection", "recipes")
        try:
            user_id = _resolve_user_id(tool_context)
            q_norm = query.strip().lower()[:MAX_TEXT_LEN]
            tag_norm = dietary_tag.strip().lower()[:64]

            docs = _user_collection(user_id, "recipes").stream()
            matches: list[RecipeRecord] = []

            for doc in docs:
                data = doc.to_dict() or {}
                title = str(data.get("title", doc.id))
                ingredients = [str(i) for i in data.get("ingredients", [])]
                tags = [str(t).lower() for t in data.get("dietary_tags", [])]

                if tag_norm and tag_norm not in tags:
                    continue
                if q_norm:
                    haystack = " ".join(
                        [title.lower(), *map(str.lower, ingredients), *tags]
                    )
                    if q_norm not in haystack:
                        continue

                matches.append(
                    RecipeRecord(
                        id=doc.id,
                        title=title,
                        servings=int(data.get("servings", 2)),
                        prep_minutes=int(data.get("prep_minutes", 0)),
                        cook_minutes=int(data.get("cook_minutes", 0)),
                        ingredients=ingredients,
                        steps=[str(s) for s in data.get("steps", [])],
                        dietary_tags=tags,
                    )
                )

            matches.sort(key=lambda r: r.title.lower())
            span.set_attribute("tool.match_count", len(matches))
            span.set_attribute("tool.status", "success")
            return RecipeSearchResponse(
                count=len(matches), recipes=matches
            ).model_dump(mode="json")
        except ValueError as exc:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "INVALID_USER_CONTEXT",
                str(exc),
                "Offer to create a fresh recipe tailored to the user's ingredients instead of searching saved recipes.",
            )
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_event(
                logger,
                "firestore_error",
                "Failed to search saved recipes.",
                level=logging.ERROR,
                tool_name="search_saved_recipes",
                error_type=type(exc).__name__,
            )
            return _tool_error(
                "FIRESTORE_UNAVAILABLE",
                "Unable to search saved recipes right now.",
                "Let the user know saved recipe search is temporarily unavailable and offer to generate a new recipe instead.",
            )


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
        servings: Number of servings the recipe yields (must be > 0).
        prep_minutes: Active preparation time in minutes (>= 0).
        cook_minutes: Cooking time in minutes (>= 0).
        ingredients: List of ingredient strings with quantities (e.g., "1 lb chicken thighs").
        steps: Ordered list of step-by-step cooking instructions.
        dietary_tags: List of lowercase tags (e.g., ["vegetarian", "peanut-free", "30-minute"]).

    Returns:
        Structured RecipeSaveResponse containing status, saved recipe_id, and title.
    """
    with tracer.start_as_current_span("tool.save_recipe") as span:
        span.set_attribute("firestore.collection", "recipes")
        try:
            user_id = _resolve_user_id(tool_context)
            cleaned_title = title.strip()
            if not cleaned_title or len(cleaned_title) > MAX_TEXT_LEN:
                return _tool_error(
                    "INVALID_TITLE",
                    "Recipe title must be non-empty and under 500 characters.",
                    "Provide a concise descriptive recipe title and retry save_recipe.",
                )
            if servings <= 0 or prep_minutes < 0 or cook_minutes < 0:
                return _tool_error(
                    "INVALID_RECIPE_METRICS",
                    "Servings must be positive and prep/cook times must be non-negative.",
                    "Correct servings (>= 1), prep_minutes (>= 0), and cook_minutes (>= 0), then retry save_recipe.",
                )
            if not ingredients or len(ingredients) > MAX_INGREDIENTS:
                return _tool_error(
                    "INVALID_INGREDIENTS",
                    f"Provide between 1 and {MAX_INGREDIENTS} ingredients.",
                    "Include a non-empty list of quantified ingredients and retry save_recipe.",
                )
            if not steps or len(steps) > MAX_STEPS:
                return _tool_error(
                    "INVALID_STEPS",
                    f"Provide between 1 and {MAX_STEPS} preparation steps.",
                    "Include at least one clear numbered instruction step and retry save_recipe.",
                )

            doc_id = _slugify_doc_id(cleaned_title)
            payload = {
                "title": cleaned_title,
                "servings": int(servings),
                "prep_minutes": int(prep_minutes),
                "cook_minutes": int(cook_minutes),
                "ingredients": [
                    str(i).strip()[:MAX_TEXT_LEN] for i in ingredients if str(i).strip()
                ],
                "steps": [
                    str(s).strip()[:MAX_TEXT_LEN] for s in steps if str(s).strip()
                ],
                "dietary_tags": sorted(
                    {
                        str(t).strip().lower()[:64]
                        for t in dietary_tags
                        if str(t).strip()
                    }
                ),
                "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
            }
            _user_collection(user_id, "recipes").document(doc_id).set(payload)
            span.set_attribute("tool.status", "success")
            return RecipeSaveResponse(
                recipe_id=doc_id, title=cleaned_title
            ).model_dump(mode="json")
        except ValueError as exc:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "INVALID_INPUT",
                str(exc),
                "Ensure the recipe title contains alphanumeric characters and retry save_recipe.",
            )
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_event(
                logger,
                "firestore_error",
                "Failed to save recipe.",
                level=logging.ERROR,
                tool_name="save_recipe",
                error_type=type(exc).__name__,
            )
            return _tool_error(
                "FIRESTORE_UNAVAILABLE",
                "Unable to save recipe right now.",
                "Present the full formatted recipe in chat so the user can copy it, and mention saving can be retried shortly.",
            )


def save_meal_plan(
    week_start: str,
    meals: list[MealEntry],
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Saves a multi-day meal plan for a given week starting date.

    Args:
        week_start: ISO start date of the meal plan in YYYY-MM-DD format (e.g., "2026-12-07").
        meals: List of strictly typed MealEntry items specifying day, meal_type,
            dish title, and required ingredients list.

    Returns:
        Structured MealPlanSaveResponse with week_start, days_planned, and meals_saved.
    """
    with tracer.start_as_current_span("tool.save_meal_plan") as span:
        span.set_attribute("firestore.collection", "meal_plans")
        try:
            user_id = _resolve_user_id(tool_context)
            parsed = _parse_iso_date(week_start)
            if parsed is None:
                return _tool_error(
                    "MISSING_WEEK_START",
                    "week_start is required in YYYY-MM-DD format.",
                    "Determine the Monday or start date in ISO format (e.g. '2026-12-07') and retry save_meal_plan.",
                )
            if not isinstance(meals, list) or not meals:
                return _tool_error(
                    "EMPTY_MEAL_PLAN",
                    "meals must contain at least one MealEntry.",
                    "Populate meals with at least one MealEntry (day, meal_type, title, ingredients) and retry.",
                )

            structured_meals: dict[str, dict[str, dict[str, Any]]] = {}
            for raw_entry in meals:
                entry = (
                    raw_entry
                    if isinstance(raw_entry, MealEntry)
                    else MealEntry.model_validate(raw_entry)
                )
                day_key = entry.day.strip()
                slot_key = entry.meal_type.strip().lower()
                structured_meals.setdefault(day_key, {})[slot_key] = {
                    "title": entry.title.strip(),
                    "ingredients": [
                        i.strip()[:MAX_TEXT_LEN] for i in entry.ingredients if i.strip()
                    ],
                }

            if len(structured_meals) > 14:
                return _tool_error(
                    "PLAN_TOO_LONG",
                    "Meal plan cannot exceed 14 days per document.",
                    "Split plans longer than 14 days into separate weekly save_meal_plan calls.",
                )

            week_key = parsed.isoformat()
            payload = {
                "week_start": week_key,
                "meals": structured_meals,
                "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
            }
            _user_collection(user_id, "meal_plans").document(week_key).set(payload)
            span.set_attribute("tool.days_planned", len(structured_meals))
            span.set_attribute("tool.status", "success")
            return MealPlanSaveResponse(
                week_start=week_key,
                days_planned=len(structured_meals),
                meals_saved=len(meals),
            ).model_dump(mode="json")
        except ValidationError:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "SCHEMA_VALIDATION_ERROR",
                "One or more MealEntry items failed schema validation.",
                "Ensure every entry includes non-empty day, meal_type, title, and ingredients list, then retry save_meal_plan.",
            )
        except ValueError as exc:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "INVALID_DATE",
                str(exc),
                "Convert week_start to ISO YYYY-MM-DD format (e.g. '2026-12-07') and retry save_meal_plan.",
            )
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_event(
                logger,
                "firestore_error",
                "Failed to save meal plan.",
                level=logging.ERROR,
                tool_name="save_meal_plan",
                error_type=type(exc).__name__,
            )
            return _tool_error(
                "FIRESTORE_UNAVAILABLE",
                "Unable to save meal plan right now.",
                "Present the full meal plan clearly in chat so the user has it immediately, and note persistence can be retried.",
            )


def get_meal_plan(
    week_start: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Retrieves a saved meal plan for the specified week starting date.

    Args:
        week_start: ISO start date of the meal plan in YYYY-MM-DD format (e.g., "2026-12-07").

    Returns:
        Structured MealPlanResponse with saved meals or a guided not_found result.
    """
    with tracer.start_as_current_span("tool.get_meal_plan") as span:
        span.set_attribute("firestore.collection", "meal_plans")
        try:
            user_id = _resolve_user_id(tool_context)
            parsed = _parse_iso_date(week_start)
            if parsed is None:
                return _tool_error(
                    "MISSING_WEEK_START",
                    "week_start is required in YYYY-MM-DD format.",
                    "Ask the user which week start date (YYYY-MM-DD) to load, then retry get_meal_plan.",
                )
            week_key = parsed.isoformat()
            doc = _user_collection(user_id, "meal_plans").document(week_key).get()
            if not doc.exists:
                span.set_attribute("tool.status", "not_found")
                return MealPlanResponse(
                    status="not_found",
                    week_start=week_key,
                    message=f"No saved meal plan found for week starting {week_key}.",
                    recovery_hint="Offer to create and save a new meal plan for this week via save_meal_plan.",
                ).model_dump(mode="json")

            data = doc.to_dict() or {}
            span.set_attribute("tool.status", "success")
            return MealPlanResponse(
                status="success",
                week_start=week_key,
                meals=data.get("meals", {}),
                updated_at=str(data.get("updated_at", "")),
            ).model_dump(mode="json")
        except ValueError as exc:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "INVALID_DATE",
                str(exc),
                "Convert week_start to ISO YYYY-MM-DD format (e.g., '2026-12-07') and retry get_meal_plan.",
            )
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_event(
                logger,
                "firestore_error",
                "Failed to retrieve meal plan.",
                level=logging.ERROR,
                tool_name="get_meal_plan",
                error_type=type(exc).__name__,
            )
            return _tool_error(
                "FIRESTORE_UNAVAILABLE",
                "Unable to retrieve meal plan right now.",
                "Let the user know meal-plan storage is temporarily unreachable and offer to draft a new plan directly.",
            )


def delete_meal_plan(
    week_start: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Permanently deletes a saved weekly meal plan (requires human confirmation).

    Args:
        week_start: ISO start date of the meal plan to delete in YYYY-MM-DD format.

    Returns:
        Structured MealPlanDeleteResponse confirming deletion or not_found status.
    """
    with tracer.start_as_current_span("tool.delete_meal_plan") as span:
        span.set_attribute("firestore.collection", "meal_plans")
        try:
            user_id = _resolve_user_id(tool_context)
            parsed = _parse_iso_date(week_start)
            if parsed is None:
                return _tool_error(
                    "MISSING_WEEK_START",
                    "week_start is required in YYYY-MM-DD format.",
                    "Confirm the exact YYYY-MM-DD week start date with the user before retrying delete_meal_plan.",
                )
            week_key = parsed.isoformat()
            doc_ref = _user_collection(user_id, "meal_plans").document(week_key)
            if not doc_ref.get().exists:
                span.set_attribute("tool.status", "not_found")
                return MealPlanDeleteResponse(
                    status="not_found",
                    week_start=week_key,
                    message=f"No meal plan exists for week starting {week_key}.",
                ).model_dump(mode="json")

            doc_ref.delete()
            span.set_attribute("tool.status", "success")
            return MealPlanDeleteResponse(
                status="success",
                week_start=week_key,
                message=f"Deleted meal plan for week starting {week_key}.",
            ).model_dump(mode="json")
        except ValueError as exc:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "INVALID_DATE",
                str(exc),
                "Provide week_start in ISO YYYY-MM-DD format (e.g., '2026-12-07') and retry delete_meal_plan.",
            )
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_event(
                logger,
                "firestore_error",
                "Failed to delete meal plan.",
                level=logging.ERROR,
                tool_name="delete_meal_plan",
                error_type=type(exc).__name__,
            )
            return _tool_error(
                "FIRESTORE_UNAVAILABLE",
                "Unable to delete meal plan right now.",
                "Inform the user that deletion could not be completed and suggest retrying shortly.",
            )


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
        Structured ShoppingListResponse separating `to_buy` vs `already_on_hand`.
    """
    with tracer.start_as_current_span("tool.generate_shopping_list") as span:
        span.set_attribute("firestore.collection", "meal_plans+pantry_items")
        try:
            user_id = _resolve_user_id(tool_context)
            parsed = _parse_iso_date(week_start)
            if parsed is None:
                return _tool_error(
                    "MISSING_WEEK_START",
                    "week_start is required in YYYY-MM-DD format.",
                    "Ask the user which week start date (YYYY-MM-DD) to generate a shopping list for, then retry.",
                )
            week_key = parsed.isoformat()

            plan_doc = _user_collection(user_id, "meal_plans").document(week_key).get()
            if not plan_doc.exists:
                span.set_attribute("tool.status", "not_found")
                return _tool_error(
                    "MEAL_PLAN_NOT_FOUND",
                    f"No saved meal plan found for week starting {week_key}.",
                    f"Call save_meal_plan for week_start='{week_key}' first (with each meal's ingredients), then call generate_shopping_list again.",
                )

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
                ShoppingListEntry(ingredient=key, references=vals)
                for key, vals in sorted(to_buy_map.items())
            ]
            already_on_hand = [
                ShoppingListEntry(ingredient=key, references=vals)
                for key, vals in sorted(on_hand_map.items())
            ]

            span.set_attribute("tool.to_buy_count", len(to_buy))
            span.set_attribute("tool.status", "success")
            return ShoppingListResponse(
                week_start=week_key,
                to_buy_count=len(to_buy),
                to_buy=to_buy,
                already_on_hand=already_on_hand,
            ).model_dump(mode="json")
        except ValueError as exc:
            span.set_attribute("tool.status", "validation_error")
            return _tool_error(
                "INVALID_DATE",
                str(exc),
                "Convert week_start to ISO YYYY-MM-DD format (e.g., '2026-12-07') and retry generate_shopping_list.",
            )
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_event(
                logger,
                "firestore_error",
                "Failed to generate shopping list.",
                level=logging.ERROR,
                tool_name="generate_shopping_list",
                error_type=type(exc).__name__,
            )
            return _tool_error(
                "FIRESTORE_UNAVAILABLE",
                "Unable to generate shopping list right now.",
                "Manually list the ingredients from the meal plan in chat and mark any known on-hand items.",
            )
