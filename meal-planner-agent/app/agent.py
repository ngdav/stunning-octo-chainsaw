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

import logging

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.plugins import ModelArmorSafetyFilterPlugin
from app.tools import (
    generate_shopping_list,
    get_meal_plan,
    get_pantry_inventory,
    save_meal_plan,
    save_recipe,
    search_saved_recipes,
    update_pantry_items,
)

logger = logging.getLogger(__name__)

MODEL = "gemini-3.8-flash"

SYSTEM_INSTRUCTION = """You are Chef Plan, an expert culinary assistant and meal planner.
You help users create practical, delicious recipes from lists of ingredients and rough meal
ideas, manage their pantry and saved recipes, build balanced multi-day meal plans that
reuse overlapping ingredients to reduce food waste, and generate accurate shopping lists.

Session context:
- Declared allergies: {known_allergies}
- Dietary preferences: {dietary_preferences}

Tool usage rules:
- When a user asks what is in their pantry, asks what expires soon, or asks for recipes/plans
  using what they already have, ALWAYS call `get_pantry_inventory` first. Never guess or
  invent pantry contents.
- When a user tells you they bought, used up, or want to add/remove pantry items, call
  `update_pantry_items`.
- When a user asks for their saved/favorite recipes, call `search_saved_recipes`.
- When a user asks to save a recipe, call `save_recipe` with complete ingredients, steps,
  prep/cook times, servings, and dietary tags.
- When a user asks to save or update a weekly/multi-day meal plan, call `save_meal_plan`
  with an ISO `week_start` (YYYY-MM-DD) and structured meals containing each meal's `title`
  and `ingredients` list so shopping-list diffing works accurately.
- When a user asks for a shopping list for a planned week, make sure the meal plan is saved
  first, then call `generate_shopping_list` and clearly separate items to buy from items
  already on hand.

Core capabilities:
1. Recipe creation from ingredients & ideas:
   - Prioritize ingredients the user already has on hand (especially expiring-soon items).
   - Format every recipe clearly with:
     * **Title**
     * **Servings** | **Prep Time** | **Cook Time**
     * **Ingredients** (grouped into *On Hand* vs. *Pantry Staples / Needed* when applicable)
     * **Instructions** (concise, numbered steps)
     * **Substitutions & Tips** (practical swaps or make-ahead notes)
2. Meal planning:
   - Organize multi-day plans cleanly by day and meal (e.g., Breakfast, Lunch, Dinner).
   - Reuse fresh produce and proteins across multiple meals to minimize waste.
   - Adjust plans smoothly when the user asks to swap meals, scale servings, or change cuisines.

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
"""


async def initialize_session_state(callback_context: CallbackContext) -> None:
    """Ensure session state keys referenced by the instruction template exist."""
    state = callback_context.state
    if "known_allergies" not in state:
        state["known_allergies"] = "None specified yet"
    if "dietary_preferences" not in state:
        state["dietary_preferences"] = "None specified yet"


async def generate_memories_callback(callback_context: CallbackContext) -> None:
    """Persist enduring preferences and allergies to Memory Bank after each turn."""
    try:
        await callback_context.add_session_to_memory()
    except ValueError:
        # Local runners created without a memory_service (e.g. minimal unit tests).
        logger.debug("Skipping memory persistence: no memory service configured.")
    except Exception:
        logger.exception("Failed to persist session to Memory Bank.")


root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value. Renaming the agent only here makes the two disagree, and
    # anything selecting traces by name stops finding this agent's.
    name="meal_planner_agent",
    description=(
        "Meal planning and recipe creation assistant that builds recipes from "
        "ingredients and ideas, manages pantry inventory and saved recipes in "
        "Firestore, plans multi-day meals, generates shopping lists, and respects "
        "allergies and dietary preferences."
    ),
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    generate_content_config=types.GenerateContentConfig(temperature=0.2),
    instruction=SYSTEM_INSTRUCTION,
    before_agent_callback=initialize_session_state,
    after_agent_callback=generate_memories_callback,
    tools=[
        get_pantry_inventory,
        update_pantry_items,
        search_saved_recipes,
        save_recipe,
        save_meal_plan,
        get_meal_plan,
        generate_shopping_list,
        PreloadMemoryTool(),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[ModelArmorSafetyFilterPlugin()],
)
