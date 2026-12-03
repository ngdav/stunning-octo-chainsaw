"""Deterministic unit tests for Pydantic-validated Firestore culinary tools (offline)."""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.tools import FunctionTool

from app import tools
from app.schemas import MealEntry, PantryItemUpdate


class FakeDocSnapshot:
    def __init__(self, doc_id: str, data: dict[str, Any] | None) -> None:
        self.id = doc_id
        self._data = data
        self.exists = data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None


class FakeDocRef:
    def __init__(self, store: dict[str, dict[str, Any]], doc_id: str) -> None:
        self._store = store
        self._doc_id = doc_id

    def collection(self, name: str) -> FakeCollectionRef:
        key = f"{self._doc_id}/{name}"
        substore = self._store.setdefault(key, {})
        return FakeCollectionRef(substore)

    def set(self, data: dict[str, Any], merge: bool = False) -> None:
        if merge and self._doc_id in self._store:
            self._store[self._doc_id].update(data)
        else:
            self._store[self._doc_id] = dict(data)

    def get(self) -> FakeDocSnapshot:
        return FakeDocSnapshot(self._doc_id, self._store.get(self._doc_id))

    def delete(self) -> None:
        self._store.pop(self._doc_id, None)


class FakeCollectionRef:
    def __init__(self, store: dict[str, Any]) -> None:
        self._store = store

    def document(self, doc_id: str) -> FakeDocRef:
        return FakeDocRef(self._store, doc_id)

    def stream(self) -> list[FakeDocSnapshot]:
        return [
            FakeDocSnapshot(doc_id, data)
            for doc_id, data in self._store.items()
            if isinstance(data, dict)
        ]


class FakeFirestoreClient:
    def __init__(self) -> None:
        self._collections: dict[str, dict[str, Any]] = {}

    def collection(self, name: str) -> FakeCollectionRef:
        return FakeCollectionRef(self._collections.setdefault(name, {}))


def _make_context(user_id: str = "alice") -> Any:
    return SimpleNamespace(
        _invocation_context=SimpleNamespace(
            session=SimpleNamespace(user_id=user_id)
        ),
        state={},
    )


@pytest.fixture(autouse=True)
def fake_firestore() -> FakeFirestoreClient:
    client = FakeFirestoreClient()
    tools.set_firestore_client(client)
    yield client
    tools.set_firestore_client(None)


def test_pantry_update_list_and_expiry_classification() -> None:
    ctx = _make_context("alice")
    today = datetime.date.today()

    res = tools.update_pantry_items(
        items=[
            PantryItemUpdate(
                name="baby spinach",
                quantity=1,
                unit="bag",
                category="produce",
                expires_on=(today + datetime.timedelta(days=1)).isoformat(),
                remove=False,
            ),
            PantryItemUpdate(
                name="old milk",
                quantity=1,
                unit="carton",
                category="dairy",
                expires_on=(today - datetime.timedelta(days=2)).isoformat(),
                remove=False,
            ),
            PantryItemUpdate(
                name="olive oil",
                quantity=1,
                unit="bottle",
                category="pantry",
                expires_on="",
                remove=False,
            ),
        ],
        tool_context=ctx,
    )
    assert res["status"] == "success"
    assert len(res["updated"]) == 3

    inv = tools.get_pantry_inventory(include_expired=False, tool_context=ctx)
    assert inv["status"] == "success"
    assert inv["item_count"] == 2
    assert [i["name"] for i in inv["expiring_soon"]] == ["baby spinach"]
    assert "expired_items" not in inv

    inv_all = tools.get_pantry_inventory(include_expired=True, tool_context=ctx)
    assert [i["name"] for i in inv_all["expired_items"]] == ["old milk"]

    rem = tools.update_pantry_items(
        items=[
            PantryItemUpdate(
                name="old milk",
                quantity=0,
                unit="carton",
                category="dairy",
                expires_on="",
                remove=True,
            )
        ],
        tool_context=ctx,
    )
    assert rem["status"] == "success"
    assert rem["removed"] == ["old milk"]


def test_save_and_search_recipes() -> None:
    ctx = _make_context("alice")
    saved = tools.save_recipe(
        title="Spinach Feta Omelette",
        servings=2,
        prep_minutes=5,
        cook_minutes=8,
        ingredients=["4 eggs", "2 cups baby spinach", "2 oz feta cheese"],
        steps=["Whisk eggs.", "Cook spinach, add eggs and feta, fold."],
        dietary_tags=["vegetarian", "gluten-free"],
        tool_context=ctx,
    )
    assert saved["status"] == "success"
    assert saved["recipe_id"] == "spinach-feta-omelette"

    found = tools.search_saved_recipes(
        query="spinach", dietary_tag="vegetarian", tool_context=ctx
    )
    assert found["status"] == "success"
    assert found["count"] == 1
    assert found["recipes"][0]["title"] == "Spinach Feta Omelette"

    none_found = tools.search_saved_recipes(
        query="spinach", dietary_tag="vegan", tool_context=ctx
    )
    assert none_found["count"] == 0


def test_meal_plan_save_get_delete_and_shopping_list_diff() -> None:
    ctx = _make_context("alice")
    today = datetime.date.today()

    tools.update_pantry_items(
        items=[
            PantryItemUpdate(
                name="chicken thighs",
                quantity=2,
                unit="lbs",
                category="protein",
                expires_on=(today + datetime.timedelta(days=2)).isoformat(),
                remove=False,
            ),
            PantryItemUpdate(
                name="lemons",
                quantity=2,
                unit="pieces",
                category="produce",
                expires_on=(today + datetime.timedelta(days=5)).isoformat(),
                remove=False,
            ),
            PantryItemUpdate(
                name="expired spinach",
                quantity=1,
                unit="bag",
                category="produce",
                expires_on=(today - datetime.timedelta(days=1)).isoformat(),
                remove=False,
            ),
        ],
        tool_context=ctx,
    )

    plan_res = tools.save_meal_plan(
        week_start="2026-12-07",
        meals=[
            MealEntry(
                day="Monday",
                meal_type="dinner",
                title="Lemon Chicken",
                ingredients=[
                    "1.5 lbs chicken thighs",
                    "1 lemon, juiced",
                    "2 cups fresh broccoli",
                ],
            ),
            MealEntry(
                day="Tuesday",
                meal_type="dinner",
                title="Garlic Pasta",
                ingredients=["8 oz penne pasta", "3 cloves garlic"],
            ),
        ],
        tool_context=ctx,
    )
    assert plan_res["status"] == "success"
    assert plan_res["days_planned"] == 2
    assert plan_res["meals_saved"] == 2

    loaded = tools.get_meal_plan(week_start="2026-12-07", tool_context=ctx)
    assert loaded["status"] == "success"
    assert "Monday" in loaded["meals"]

    shopping = tools.generate_shopping_list(week_start="2026-12-07", tool_context=ctx)
    assert shopping["status"] == "success"
    to_buy_names = {item["ingredient"] for item in shopping["to_buy"]}
    on_hand_names = {item["ingredient"] for item in shopping["already_on_hand"]}

    assert "chicken thighs" in on_hand_names
    assert "lemon" in on_hand_names
    assert "broccoli" in to_buy_names
    assert "penne pasta" in to_buy_names
    assert "garlic" in to_buy_names

    deleted = tools.delete_meal_plan(week_start="2026-12-07", tool_context=ctx)
    assert deleted["status"] == "success"
    after_delete = tools.get_meal_plan(week_start="2026-12-07", tool_context=ctx)
    assert after_delete["status"] == "not_found"
    assert after_delete["recovery_hint"]


def test_user_data_isolation_and_path_traversal_blocked() -> None:
    alice_ctx = _make_context("alice")
    bob_ctx = _make_context("bob")
    evil_ctx = _make_context("../alice")

    tools.update_pantry_items(
        items=[
            PantryItemUpdate(
                name="secret truffles",
                quantity=1,
                unit="oz",
                category="pantry",
                expires_on="",
                remove=False,
            )
        ],
        tool_context=alice_ctx,
    )

    bob_inv = tools.get_pantry_inventory(include_expired=True, tool_context=bob_ctx)
    assert bob_inv["status"] == "success"
    assert bob_inv["item_count"] == 0

    evil_inv = tools.get_pantry_inventory(include_expired=True, tool_context=evil_ctx)
    assert evil_inv["status"] == "error"
    assert evil_inv["error_code"] == "INVALID_USER_CONTEXT"
    assert evil_inv["recovery_hint"]


def test_guided_errors_include_error_code_and_recovery_hint() -> None:
    ctx = _make_context("alice")

    bad_date = tools.get_meal_plan(week_start="12/07/2026", tool_context=ctx)
    assert bad_date["status"] == "error"
    assert bad_date["error_code"] == "INVALID_DATE"
    assert "YYYY-MM-DD" in bad_date["recovery_hint"]

    missing_plan = tools.generate_shopping_list(
        week_start="2026-12-14", tool_context=ctx
    )
    assert missing_plan["status"] == "error"
    assert missing_plan["error_code"] == "MEAL_PLAN_NOT_FOUND"
    assert "save_meal_plan" in missing_plan["recovery_hint"]

    too_many = tools.update_pantry_items(
        items=[
            PantryItemUpdate(
                name=f"item-{i}",
                quantity=1,
                unit="pcs",
                category="pantry",
                expires_on="",
                remove=False,
            )
            for i in range(51)
        ],
        tool_context=ctx,
    )
    assert too_many["status"] == "error"
    assert too_many["error_code"] == "BATCH_LIMIT_EXCEEDED"
    assert too_many["recovery_hint"]


def test_hitl_pantry_confirmation_predicate() -> None:
    safe_add = [
        PantryItemUpdate(
            name="salmon",
            quantity=1,
            unit="lb",
            category="protein",
            expires_on="2026-12-06",
            remove=False,
        )
    ]
    assert tools.needs_pantry_confirmation(safe_add) is False

    deletion = [
        PantryItemUpdate(
            name="salmon",
            quantity=0,
            unit="lb",
            category="protein",
            expires_on="",
            remove=True,
        )
    ]
    assert tools.needs_pantry_confirmation(deletion) is True

    bulk_edit = [
        PantryItemUpdate(
            name=f"item-{i}",
            quantity=1,
            unit="pcs",
            category="pantry",
            expires_on="",
            remove=False,
        )
        for i in range(5)
    ]
    assert tools.needs_pantry_confirmation(bulk_edit) is True


def test_all_tools_produce_valid_adk_function_declarations() -> None:
    tool_funcs = [
        tools.get_pantry_inventory,
        tools.update_pantry_items,
        tools.search_saved_recipes,
        tools.save_recipe,
        tools.save_meal_plan,
        tools.get_meal_plan,
        tools.delete_meal_plan,
        tools.generate_shopping_list,
    ]
    for fn in tool_funcs:
        ft = FunctionTool(fn)
        decl = ft._get_declaration()
        assert decl is not None
        assert decl.name == fn.__name__
        schema = decl.parameters_json_schema or {}
        assert "tool_context" not in schema.get("properties", {})
