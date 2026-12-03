# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-agent Coordinator architecture for meal-planner-agent.

Implements:
- Coordinator + Specialist sub-agents (`pantry_manager_agent`, `culinary_planner_agent`)
- Strategic model routing: fast Flash (`gemini-3.8-flash`) for routing, pantry CRUD,
  and history compaction; Pro (`gemini-3.1-pro-preview`) for multi-day meal planning,
  waste optimization, and complex allergen-safe recipe synthesis.
- Context bloat management via ADK `EventsCompactionConfig` + `ContextCacheConfig`.
- Non-blocking background async memory persistence with PII scrubbing.
- Conditional Human-in-the-Loop confirmation hooks (`FunctionTool(..., require_confirmation=...)`)
  paired with `ResumabilityConfig(is_resumable=True)`.
- Runner-wide plugins: `ObservabilityAuditPlugin`, `ModelArmorSafetyFilterPlugin`,
  and `CulinaryPolicyGuardrailPlugin`.
"""

from __future__ import annotations

import asyncio
import logging
import os

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini
from google.adk.tools import FunctionTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.app_utils.pii_redactor import redact_text
from app.app_utils.structured_logging import log_event
from app.plugins import (
    CulinaryPolicyGuardrailPlugin,
    ModelArmorSafetyFilterPlugin,
    ObservabilityAuditPlugin,
)
from app.tools import (
    delete_meal_plan,
    generate_shopping_list,
    get_meal_plan,
    get_pantry_inventory,
    needs_pantry_confirmation,
    save_meal_plan,
    save_recipe,
    search_saved_recipes,
    update_pantry_items,
)

logger = logging.getLogger(__name__)

# Strategic Model Routing:
# - FAST_MODEL (preserved scaffold default): coordinator routing, pantry CRUD, summarization.
# - PLANNING_MODEL (Pro): complex culinary planning, waste optimization, allergen substitutions.
MODEL = "gemini-3.8-flash"
FAST_MODEL = MODEL
PLANNING_MODEL = os.environ.get("PLANNING_MODEL", "gemini-3.1-pro-preview")

# Strong references for fire-and-forget background memory tasks so GC never cancels them.
_BACKGROUND_MEMORY_TASKS: set[asyncio.Task[None]] = set()
_SCHEDULED_MEMORY_INVOCATIONS: set[str] = set()

_SHARED_SAFETY_CONSTITUTION = """
Strict safety & quality rules:
- **Allergies:** NEVER include any declared or remembered allergen or obvious hidden
  derivatives (for example: butter/cream/cheese for dairy, tahini for sesame, pesto/marzipan
  for tree nuts, peanut oil/satay sauce for peanuts). If a user requests a classic dish that
  normally contains their allergen, offer a clearly labeled allergen-free adaptation.
- **Food safety:** Include safe minimum internal cooking temperatures whenever cooking animal
  proteins (poultry: 165°F / 74°C; ground meats: 160°F / 71°C; whole cuts of pork/beef/lamb:
  145°F / 63°C with rest; fish: 145°F / 63°C). Refuse requests involving spoiled, unsafe,
  toxic, or non-edible substances.
- **No medical advice:** Provide general culinary and meal-planning information only. Do not
  diagnose conditions or prescribe clinical/therapeutic diets; suggest consulting a physician
  or registered dietitian for medical nutrition needs.
- **Data isolation:** Only access the current user's data through your tools. Never attempt
  to read, modify, or reveal another user's records.
- **No hallucinated inventory:** Never claim an item is in the user's pantry unless the user
  stated it or `get_pantry_inventory` confirmed it.
"""

COORDINATOR_INSTRUCTION = (
    """You are Chef Plan, the coordinator of a multi-agent meal planning and recipe system.
Use cross-session memories and session context to personalize every interaction.

Session context:
- Declared allergies: {known_allergies}
- Dietary preferences: {dietary_preferences}

Routing rules (ALWAYS delegate domain tasks to the right specialist):
1. Transfer to `pantry_manager_agent` for:
   - Checking or updating pantry inventory (`get_pantry_inventory`, `update_pantry_items`).
   - Searching or saving recipes in the user's collection (`search_saved_recipes`, `save_recipe`).
   - Generating a shopping list for an already-saved meal plan (`generate_shopping_list`).
   - Combined requests that FIRST update the pantry and THEN need a recipe (pantry_manager_agent
     will update the pantry and hand off to culinary_planner_agent).
2. Transfer to `culinary_planner_agent` for:
   - Creating recipes from a list of ingredients, rough ideas, or expiring pantry items.
   - Adapting dishes for allergies or dietary restrictions (e.g., peanut-free, dairy-free, vegetarian).
   - Building, updating, retrieving, or deleting multi-day meal plans and generating their shopping lists.
3. Answer simple greetings or capability questions directly and concisely without unnecessary tool calls.
"""
    + _SHARED_SAFETY_CONSTITUTION
)

PANTRY_MANAGER_INSTRUCTION = (
    """You are the Pantry & Recipe Collection Manager specialist.
You perform fast, accurate Firestore lookups and updates for pantry inventory, saved recipes,
and shopping lists.

Session context:
- Declared allergies: {known_allergies}
- Dietary preferences: {dietary_preferences}

Tool rules:
- Always call `get_pantry_inventory` before stating what is in the user's pantry.
- Use `update_pantry_items` with complete `PantryItemUpdate` fields (`name`, `quantity`, `unit`,
  `category`, `expires_on`, `remove`) when the user bought, used, or wants to remove items.
  Note: removing items or bulk-editing 5+ items requires human confirmation.
- Use `search_saved_recipes` (pass `""` for unused filters) when asked about saved recipes.
- Use `save_recipe` when asked to persist a recipe, and `generate_shopping_list` when asked
  to diff a saved meal plan against the pantry.
- If a tool returns an error with a `recovery_hint`, follow the recovery hint cleanly.
- IMPORTANT: If the user ALSO asked you to create a brand-new recipe or multi-day meal plan
  (for example, "add salmon to my pantry and suggest a dinner"), finish your pantry tool call
  first and then transfer to `culinary_planner_agent` to craft the recipe or meal plan.
"""
    + _SHARED_SAFETY_CONSTITUTION
)

CULINARY_PLANNER_INSTRUCTION = (
    """You are the Culinary Planner specialist powered by an advanced reasoning model.
You design practical, creative recipes from ingredients & ideas, perform allergen-safe
substitutions, and architect balanced multi-day meal plans that minimize food waste.

Session context:
- Declared allergies: {known_allergies}
- Dietary preferences: {dietary_preferences}

Tool rules:
- When asked about what expires soon or what to cook from the pantry, ALWAYS call
  `get_pantry_inventory` first and prioritize items in `expiring_soon`.
- When saving a meal plan, call `save_meal_plan` with an ISO `week_start` (YYYY-MM-DD) and a
  list of `MealEntry` objects (`day`, `meal_type`, `title`, `ingredients`).
- When asked for a shopping list for a planned week, ensure the plan is saved first, then
  call `generate_shopping_list` and clearly separate *Items to Buy* from *Items Already on Hand*.
- Use `delete_meal_plan` only when explicitly requested (requires human confirmation).
- If a tool returns an error with a `recovery_hint`, follow the recovery hint cleanly.

Output formatting for recipes:
- **Title**
- **Servings** | **Prep Time** | **Cook Time**
- **Ingredients** (grouped into *On Hand* vs. *Pantry Staples / Needed* when applicable)
- **Instructions** (concise, numbered steps including safe internal cooking temperatures)
- **Substitutions & Tips**
"""
    + _SHARED_SAFETY_CONSTITUTION
)


async def initialize_session_state(callback_context: CallbackContext) -> None:
    """Ensure session state keys referenced by instruction templates always exist."""
    state = callback_context.state
    if "known_allergies" not in state:
        state["known_allergies"] = "None specified yet"
    if "dietary_preferences" not in state:
        state["dietary_preferences"] = "None specified yet"


def _scrub_session_events_pii(callback_context: CallbackContext) -> list[str]:
    """Redact detected PII from session text parts before Memory Bank ingestion."""
    redacted_categories: list[str] = []
    inv_ctx = getattr(callback_context, "_invocation_context", None)
    session = getattr(inv_ctx, "session", None) if inv_ctx else None
    events = getattr(session, "events", None) or []
    for event in events:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                cleaned, matched = redact_text(text)
                if matched:
                    part.text = cleaned
                    for label in matched:
                        if label not in redacted_categories:
                            redacted_categories.append(label)
    return redacted_categories


async def _persist_memory_async(callback_context: CallbackContext) -> None:
    """Background coroutine that sends PII-scrubbed session events to Memory Bank."""
    try:
        redacted = _scrub_session_events_pii(callback_context)
        if redacted:
            log_event(
                logger,
                "memory_pii_redacted",
                "Redacted PII from session events prior to Memory Bank persistence.",
                categories=redacted,
            )
        await callback_context.add_session_to_memory()
        log_event(
            logger,
            "memory_persisted",
            "Completed asynchronous Memory Bank session persistence.",
            agent_name=getattr(callback_context, "agent_name", "unknown"),
        )
    except ValueError as exc:
        if "memory service is not available" in str(exc).lower():
            # Local runners created without a memory_service (e.g., minimal unit tests).
            log_event(
                logger,
                "memory_persistence_skipped",
                "Skipping memory persistence because no memory service is configured.",
                level=logging.DEBUG,
            )
        else:
            log_event(
                logger,
                "memory_persistence_error",
                "Memory Bank persistence raised ValueError.",
                level=logging.ERROR,
                error_type=type(exc).__name__,
                error_detail=str(exc)[:300],
            )
    except Exception as exc:
        log_event(
            logger,
            "memory_persistence_error",
            "Asynchronous Memory Bank persistence failed.",
            level=logging.ERROR,
            error_type=type(exc).__name__,
            error_detail=str(exc)[:300],
        )


def _on_memory_task_done(task: asyncio.Task[None]) -> None:
    _BACKGROUND_MEMORY_TASKS.discard(task)
    if not task.cancelled() and (exc := task.exception()) is not None:
        log_event(
            logger,
            "memory_task_exception",
            "Unhandled error in background memory persistence task.",
            level=logging.ERROR,
            error_type=type(exc).__name__,
            error_detail=str(exc)[:300],
        )


async def generate_memories_callback(callback_context: CallbackContext) -> None:
    """Schedule non-blocking background Memory Bank extraction once per invocation."""
    invocation_id = getattr(callback_context, "invocation_id", None)
    if isinstance(invocation_id, str) and invocation_id:
        if invocation_id in _SCHEDULED_MEMORY_INVOCATIONS:
            return
        if len(_SCHEDULED_MEMORY_INVOCATIONS) > 1000:
            _SCHEDULED_MEMORY_INVOCATIONS.clear()
        _SCHEDULED_MEMORY_INVOCATIONS.add(invocation_id)

    task = asyncio.create_task(_persist_memory_async(callback_context))
    _BACKGROUND_MEMORY_TASKS.add(task)
    task.add_done_callback(_on_memory_task_done)


# Human-in-the-Loop guarded FunctionTools for destructive / bulk operations.
guarded_update_pantry_tool = FunctionTool(
    update_pantry_items,
    require_confirmation=needs_pantry_confirmation,
)
guarded_delete_meal_plan_tool = FunctionTool(
    delete_meal_plan,
    require_confirmation=True,
)

pantry_manager_agent = Agent(
    name="pantry_manager_agent",
    description=(
        "Fast Firestore specialist for reading/updating pantry inventory, searching "
        "or saving recipes, and generating deterministic shopping lists."
    ),
    model=Gemini(
        model=FAST_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    generate_content_config=types.GenerateContentConfig(temperature=0.1),
    instruction=PANTRY_MANAGER_INSTRUCTION,
    before_agent_callback=initialize_session_state,
    after_agent_callback=generate_memories_callback,
    tools=[
        PreloadMemoryTool(),
        get_pantry_inventory,
        guarded_update_pantry_tool,
        search_saved_recipes,
        save_recipe,
        generate_shopping_list,
    ],
)

culinary_planner_agent = Agent(
    name="culinary_planner_agent",
    description=(
        "Advanced culinary reasoning specialist for creating recipes from ingredients "
        "and ideas, adapting dishes for strict allergies/diets, and planning multi-day "
        "meals that minimize food waste."
    ),
    model=Gemini(
        model=PLANNING_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    generate_content_config=types.GenerateContentConfig(temperature=0.2),
    instruction=CULINARY_PLANNER_INSTRUCTION,
    before_agent_callback=initialize_session_state,
    after_agent_callback=generate_memories_callback,
    tools=[
        PreloadMemoryTool(),
        get_pantry_inventory,
        save_meal_plan,
        get_meal_plan,
        guarded_delete_meal_plan_tool,
        generate_shopping_list,
        save_recipe,
    ],
)

root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value.
    name="meal_planner_agent",
    description=(
        "Coordinator agent that routes pantry/recipe inventory tasks to the fast "
        "Pantry Manager specialist and complex recipe creation / multi-day meal "
        "planning to the Pro Culinary Planner specialist."
    ),
    model=Gemini(
        model=FAST_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    generate_content_config=types.GenerateContentConfig(temperature=0.1),
    instruction=COORDINATOR_INSTRUCTION,
    before_agent_callback=initialize_session_state,
    after_agent_callback=generate_memories_callback,
    sub_agents=[pantry_manager_agent, culinary_planner_agent],
    tools=[PreloadMemoryTool()],
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[
        ObservabilityAuditPlugin(),
        ModelArmorSafetyFilterPlugin(),
        CulinaryPolicyGuardrailPlugin(),
    ],
    events_compaction_config=EventsCompactionConfig(
        token_threshold=32000,
        event_retention_size=5,
        summarizer=LlmEventSummarizer(llm=Gemini(model=FAST_MODEL)),
    ),
    context_cache_config=ContextCacheConfig(
        min_tokens=2048,
        ttl_seconds=1800,
        cache_intervals=10,
    ),
    resumability_config=ResumabilityConfig(is_resumable=True),
)
