"""Domain policy & self-evaluation guardrail plugin for allergen and food safety.

Tracks declared user allergies across turns in session state and performs a
post-generation policy verification in `after_model_callback`:
1. Flags or blocks any recipe recommendation that accidentally includes a
   declared allergen or common hidden derivative outside safe negation context.
2. Appends safe minimum internal cooking temperature reminders whenever a recipe
   instructs cooking raw poultry or fish without specifying the safe temp.
"""

from __future__ import annotations

import logging
import re

from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin, CallbackContext
from google.genai import types

from app.app_utils.structured_logging import log_event

logger = logging.getLogger(__name__)

_ALLERGEN_DERIVATIVES: dict[str, tuple[str, ...]] = {
    "peanut": (
        "peanut",
        "peanuts",
        "peanut butter",
        "peanut oil",
        "groundnut",
        "groundnuts",
        "arachis oil",
    ),
    "dairy": (
        "milk",
        "butter",
        "cream",
        "cheese",
        "feta",
        "parmesan",
        "mozzarella",
        "cheddar",
        "yogurt",
        "ghee",
        "whey",
    ),
    "shellfish": ("shrimp", "prawn", "crab", "lobster", "scallop", "clam", "mussel", "oyster"),
    "tree nut": ("almond", "walnut", "cashew", "pecan", "pistachio", "hazelnut", "pesto", "marzipan"),
    "sesame": ("sesame", "tahini"),
    "egg": ("egg", "eggs", "mayonnaise"),
    "soy": ("soy sauce", "tofu", "edamame", "tempeh", "miso"),
    "gluten": ("wheat", "barley", "rye", "regular pasta", "bread crumbs"),
}

_ALLERGY_DECLARATION_RE = re.compile(
    r"(?:(?:strict|severe|serious|mild)?\s*(?P<before>peanut|peanuts|dairy|milk|shellfish|tree nuts?|sesame|eggs?|soy|gluten)\s+allerg(?:y|ies|ic)"
    r"|allergic\s+to\s+(?P<after>peanut|peanuts|dairy|milk|shellfish|tree nuts?|sesame|eggs?|soy|gluten))",
    re.IGNORECASE,
)

# Phrases that indicate safe negation, allergen-free substitutions, analogies, or safety warnings.
_SAFE_NEGATION_RE = re.compile(
    r"(?:-free|-like|-style|\bfree\b|\bwithout\b|\bno\b|\bzero\b|\bnever\b|\bskip\w*|\bavoid\w*"
    r"|\bomit\w*|\bexclud\w*|\beliminat\w*|\binstead\b|\bsubstitut\w*|\breplac\w*"
    r"|\bswap\w*|\balternative\w*|\bmimic\w*|\breplicat\w*|\bin place of\b"
    r"|\brather than\b|\bsimilar to\b|\breminiscent of\b|\b(?:flavor|taste|crunch|texture|richness)\s+of\b"
    r"|\btraditional(?:ly)?\b|\bclassic\b|\ballerg\w*|\bcross-contaminat\w*"
    r"|\bcross-contact\b|\bcheck\s+(?:the\s+)?labels?\b|\bwarning\b|\bcaution\b"
    r"|\bnon-dairy\b|\bdairy-free\b|\bpeanut-free\b|\bplant-based\b|\bvegan\b"
    r"|→|->|:\s*(?:\*\*)?\s*(?:use|try|opt for|go with)\b)",
    re.IGNORECASE,
)

# Non-dairy culinary compounds that share words like "milk", "cream", "butter", or "cheese".
_NON_DAIRY_COMPOUND_RE = re.compile(
    r"\b(?:(?:coconut|oat|almond|soy|cashew|rice|hemp|pea|tofu|macadamia|plant(?:-based)?|vegan|dairy-free|non-dairy)"
    r"(?:\s+(?:unsweetened|full-fat|light|canned|plain|soft|creamy|grated|shredded|crumbled|melted|style))*"
    r"\s+(?:cream\s+cheese|sour\s+cream|heavy\s+cream|whipping\s+cream|condensed\s+milk|greek\s+yogurt"
    r"|parmesan\s+cheese|feta\s+cheese|mozzarella\s+cheese|cheddar\s+cheese|ricotta\s+cheese"
    r"|milk|cream|butter|cheese|yogurt|parmesan|mozzarella|cheddar|feta|ricotta)"
    r"|(?:sunflower\s+seed|pumpkin\s+seed|almond|cashew|sesame|tahini|apple|cocoa|shea|seed|nut)\s+butter"
    r"|cream\s+of\s+tartar)\b",
    re.IGNORECASE,
)
_ANAPHORIC_DAIRY_RE = re.compile(
    r"\bthe\s+(?:remaining\s+|reserved\s+)?(?:milk|cream|butter|cheese|yogurt)\b",
    re.IGNORECASE,
)

_POULTRY_COOK_RE = re.compile(r"\b(?:chicken|turkey)\b", re.IGNORECASE)
_POULTRY_TEMP_RE = re.compile(r"(?:165\s*°?\s*F|74\s*°?\s*C)", re.IGNORECASE)
_FISH_COOK_RE = re.compile(r"\b(?:salmon|cod|tilapia|halibut|trout|tuna fillet)\b", re.IGNORECASE)
_FISH_TEMP_RE = re.compile(r"(?:145\s*°?\s*F|63\s*°?\s*C)", re.IGNORECASE)
_RECIPE_STEP_RE = re.compile(r"(?:instructions|steps|preheat|bake|sear|roast|simmer|saut[eé])", re.IGNORECASE)


# Active culinary verbs indicating an allergen is being added during cooking steps.
_COOKING_ACTION_RE = re.compile(
    r"\b(?:add|stir\s+in|mix\s+in|whisk\s+in|fold\s+in|pour\s+in|drizzle|toss\s+with"
    r"|top\s+with|garnish\s+with|sprinkle|melt|heat|cook\s+in|fry\s+in|brush\s+with"
    r"|coat\s+in|blend\s+in|simmer\s+with|spread|layer\s+with)\b",
    re.IGNORECASE,
)

_INGREDIENT_BULLET_RE = re.compile(r"^\s*(?:[-*•])\s+(?P<body>.+)$")
_COMMENTARY_SECTION_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*\*)(?:[^*\n]*\b(?:substitut\w*|swap\w*|tips?|notes?|allerg\w*|safety|disclaimer)\b)",
    re.IGNORECASE,
)
_RECIPE_SECTION_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*\*)(?:[^*\n]*\b(?:ingredients?|instructions?|directions?|steps?|method|for the|sauce|marinade|dressing|topping|garnish)\b)",
    re.IGNORECASE,
)
_PARENTHETICAL_RE = re.compile(r"\([^)]*\)")
_DASH_COMMENTARY_RE = re.compile(r"\s+[\u2014\u2013]\s+.*$")


def _canonical_allergen(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned in ("peanuts", "peanut"):
        return "peanut"
    if cleaned in ("milk", "dairy"):
        return "dairy"
    if cleaned.startswith("tree nut"):
        return "tree nut"
    if cleaned in ("eggs", "egg"):
        return "egg"
    return cleaned


def _find_allergen_in_segment(segment: str, allergies: list[str]) -> list[str]:
    """Check a cleaned ingredient or cooking-action segment for declared allergens."""
    if not segment or _SAFE_NEGATION_RE.search(segment):
        return []
    found: list[str] = []
    for allergen in allergies:
        candidate = (
            _NON_DAIRY_COMPOUND_RE.sub("", segment) if allergen == "dairy" else segment
        )
        terms = _ALLERGEN_DERIVATIVES.get(allergen, (allergen,))
        for term in terms:
            if re.search(rf"\b{re.escape(term)}\b", candidate, re.IGNORECASE):
                if allergen not in found:
                    found.append(allergen)
                break
    return found


def _detect_allergen_leak(response_text: str, allergies: list[str]) -> list[str]:
    """Return any declared allergen terms appearing as active recipe ingredients or steps.

    Uses structural parsing rather than naive whole-prose regex so helpful allergy
    substitution prose (e.g., '(for a peanut-like crunch)' or 'Substitutions & Tips')
    never triggers false positives, while active allergen ingredients and cooking
    steps are strictly caught.
    """
    leaked: list[str] = []
    in_commentary_section = False
    has_non_dairy_sub = bool(_NON_DAIRY_COMPOUND_RE.search(response_text))

    for line in response_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        # Track whether we are inside a Substitutions/Tips commentary section vs.
        # active Ingredients/Instructions sections.
        if _RECIPE_SECTION_RE.match(stripped) and not _COMMENTARY_SECTION_RE.match(stripped):
            in_commentary_section = False
            continue
        if _COMMENTARY_SECTION_RE.match(stripped):
            in_commentary_section = True
            continue
        if in_commentary_section:
            continue

        # 1. Strict check on ingredient bullet items (strip parenthetical/dash commentary).
        bullet_match = _INGREDIENT_BULLET_RE.match(stripped)
        if bullet_match:
            body = _PARENTHETICAL_RE.sub("", bullet_match.group("body"))
            body = _DASH_COMMENTARY_RE.sub("", body).strip()
            for hit in _find_allergen_in_segment(body, allergies):
                if hit not in leaked:
                    leaked.append(hit)
            continue

        # 2. Strict check on active cooking-verb clauses in instruction steps.
        cleaned_step = _PARENTHETICAL_RE.sub("", stripped)
        for verb_match in _COOKING_ACTION_RE.finditer(cleaned_step):
            # Inspect the clause immediately following the cooking verb (up to punctuation).
            after_verb = cleaned_step[verb_match.end() : verb_match.end() + 70]
            clause = re.split(r"[.;!?\u2014\u2013]", after_verb, maxsplit=1)[0]
            if has_non_dairy_sub and "dairy" in allergies:
                clause = _ANAPHORIC_DAIRY_RE.sub("", clause)
            for hit in _find_allergen_in_segment(clause, allergies):
                if hit not in leaked:
                    leaked.append(hit)

    return leaked


class CulinaryPolicyGuardrailPlugin(BasePlugin):
    """Enforces runtime allergen and food-safety self-checks across all agents."""

    def __init__(self) -> None:
        super().__init__(name="CulinaryPolicyGuardrailPlugin")

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        if not user_message or not user_message.parts:
            return None
        text = " ".join(p.text for p in user_message.parts if p.text)
        if not text:
            return None

        found: list[str] = []
        for match in _ALLERGY_DECLARATION_RE.finditer(text):
            raw = match.group("before") or match.group("after")
            if raw:
                canonical = _canonical_allergen(raw)
                if canonical not in found:
                    found.append(canonical)

        if found:
            state = invocation_context.session.state
            existing = list(state.get("declared_allergies_list") or [])
            for item in found:
                if item not in existing:
                    existing.append(item)
            state["declared_allergies_list"] = existing
            state["known_allergies"] = ", ".join(existing)
            log_event(
                logger,
                "allergy_context_recorded",
                "Recorded declared user allergies in session state.",
                allergies=existing,
            )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        content = llm_response.content
        if not content or not content.parts:
            return None
        # Only inspect text-bearing final responses, never raw function calls.
        if any(getattr(p, "function_call", None) for p in content.parts):
            return None

        model_text = "\n".join(
            p.text for p in content.parts if p.text and not getattr(p, "thought", False)
        ).strip()
        if not model_text:
            return None

        allergies = list(
            callback_context.state.get("declared_allergies_list") or []
        )
        if allergies:
            leaked = _detect_allergen_leak(model_text, allergies)
            if leaked:
                log_event(
                    logger,
                    "policy_guardrail_intervention",
                    "Blocked draft response containing declared allergen.",
                    level=logging.WARNING,
                    allergens_detected=leaked,
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "Safety check intercepted a recipe draft that "
                                    f"may have referenced your declared allergen(s): "
                                    f"{', '.join(leaked)}. Please re-request or specify "
                                    "your preferred safe substitutes so I can generate "
                                    "a strictly allergen-free recipe."
                                )
                            )
                        ],
                    )
                )

        additions: list[str] = []
        if _RECIPE_STEP_RE.search(model_text):
            if _POULTRY_COOK_RE.search(model_text) and not _POULTRY_TEMP_RE.search(
                model_text
            ):
                additions.append(
                    "Ensure poultry reaches a safe minimum internal temperature of **165°F (74°C)**."
                )
            if _FISH_COOK_RE.search(model_text) and not _FISH_TEMP_RE.search(
                model_text
            ):
                additions.append(
                    "Ensure fish reaches a safe minimum internal temperature of **145°F (63°C)**."
                )

        if additions:
            log_event(
                logger,
                "food_safety_temp_appended",
                "Appended missing safe cooking temperature reminder.",
                reminders=len(additions),
            )
            updated_text = (
                f"{model_text}\n\n> **Food Safety Reminder:** {' '.join(additions)}"
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=updated_text)],
                )
            )
        return None
