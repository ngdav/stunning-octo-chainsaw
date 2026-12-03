"""Explicit Pydantic v2 input and output JSON schemas for all culinary tools.

Using strict Pydantic schemas ensures ADK emits well-typed JSON Schemas to the
LLM, validates tool arguments before touching Firestore, and guarantees every
tool response follows a predictable structured contract (including guided
recovery instructions on errors).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ToolErrorResponse(BaseModel):
    """Structured tool error with actionable recovery guidance for the LLM."""

    status: Literal["error"] = "error"
    error_code: str = Field(description="Machine-readable error category.")
    message: str = Field(description="Safe human-readable error description.")
    recovery_hint: str = Field(
        description="Actionable next step the agent should take to recover."
    )


class PantryItemUpdate(BaseModel):
    """Strict input schema for adding, updating, or removing one pantry item."""

    name: str = Field(
        min_length=1,
        max_length=200,
        description="Ingredient name, e.g. 'baby spinach' or 'chicken thighs'.",
    )
    quantity: float = Field(
        description="Numeric quantity. Set <= 0 (or remove=True) to delete the item."
    )
    unit: str = Field(
        max_length=64,
        description="Measurement unit such as 'lbs', 'bag', 'cans', 'oz', or 'pieces'.",
    )
    category: str = Field(
        max_length=64,
        description="Category such as 'produce', 'protein', 'dairy', 'grains', or 'pantry'.",
    )
    expires_on: str = Field(
        description="Expiration date in ISO YYYY-MM-DD format, or empty string '' if shelf-stable."
    )
    remove: bool = Field(
        description="Set to True to delete this item from the pantry; False to add or update."
    )


class PantryItemRecord(BaseModel):
    """Output schema representing one pantry item stored in Firestore."""

    id: str
    name: str
    quantity: int | float
    unit: str
    category: str
    expires_on: str
    days_until_expiry: int | None = None


class PantryInventoryResponse(BaseModel):
    """Output schema returned by `get_pantry_inventory`."""

    status: Literal["success"] = "success"
    item_count: int
    items: list[PantryItemRecord]
    expiring_soon: list[PantryItemRecord]
    expired_items: list[PantryItemRecord] | None = None


class PantryUpdateResponse(BaseModel):
    """Output schema returned by `update_pantry_items`."""

    status: Literal["success"] = "success"
    updated: list[str]
    removed: list[str]


class RecipeRecord(BaseModel):
    """Output schema representing one saved recipe."""

    id: str
    title: str
    servings: int
    prep_minutes: int
    cook_minutes: int
    ingredients: list[str]
    steps: list[str]
    dietary_tags: list[str]


class RecipeSearchResponse(BaseModel):
    """Output schema returned by `search_saved_recipes`."""

    status: Literal["success"] = "success"
    count: int
    recipes: list[RecipeRecord]


class RecipeSaveResponse(BaseModel):
    """Output schema returned by `save_recipe`."""

    status: Literal["success"] = "success"
    recipe_id: str
    title: str


class MealEntry(BaseModel):
    """Strict input schema for a single planned meal slot."""

    day: str = Field(
        min_length=1,
        max_length=32,
        description="Day label such as 'Monday', 'Tuesday', or ISO date '2026-12-07'.",
    )
    meal_type: str = Field(
        min_length=1,
        max_length=32,
        description="Meal slot such as 'breakfast', 'lunch', 'dinner', or 'snack'.",
    )
    title: str = Field(
        min_length=1,
        max_length=200,
        description="Dish title for this meal slot.",
    )
    ingredients: list[str] = Field(
        min_length=1,
        max_length=100,
        description="List of required ingredients so shopping-list diffing works accurately.",
    )


class MealPlanSaveResponse(BaseModel):
    """Output schema returned by `save_meal_plan`."""

    status: Literal["success"] = "success"
    week_start: str
    days_planned: int
    meals_saved: int


class MealPlanResponse(BaseModel):
    """Output schema returned by `get_meal_plan`."""

    status: Literal["success", "not_found"]
    week_start: str
    meals: dict[str, dict[str, dict[str, object]]] = Field(default_factory=dict)
    updated_at: str = ""
    message: str = ""
    recovery_hint: str = ""


class MealPlanDeleteResponse(BaseModel):
    """Output schema returned by `delete_meal_plan`."""

    status: Literal["success", "not_found"]
    week_start: str
    message: str


class ShoppingListEntry(BaseModel):
    """One grouped ingredient entry in a shopping list."""

    ingredient: str
    references: list[str]


class ShoppingListResponse(BaseModel):
    """Output schema returned by `generate_shopping_list`."""

    status: Literal["success"] = "success"
    week_start: str
    to_buy_count: int
    to_buy: list[ShoppingListEntry]
    already_on_hand: list[ShoppingListEntry]
