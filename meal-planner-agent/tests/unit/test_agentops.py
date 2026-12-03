"""Unit tests verifying AgentOps rubric criteria: multi-agent routing, compaction,
async memory, HITL hooks, policy guardrails, structured JSON logging, PII redaction,
and Secret Manager integration (100% offline).
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app.agent import (
    FAST_MODEL,
    PLANNING_MODEL,
    culinary_planner_agent,
    generate_memories_callback,
    guarded_delete_meal_plan_tool,
    guarded_update_pantry_tool,
    pantry_manager_agent,
    root_agent,
)
from app.agent import (
    app as adk_app,
)
from app.app_utils.pii_redactor import contains_pii, redact_text, redact_value
from app.app_utils.secrets import get_secret, set_secret_client
from app.app_utils.structured_logging import StructuredJsonFormatter
from app.plugins import (
    CulinaryPolicyGuardrailPlugin,
    ModelArmorSafetyFilterPlugin,
    ObservabilityAuditPlugin,
)


def test_multi_agent_topology_and_strategic_model_routing() -> None:
    sub_names = [a.name for a in root_agent.sub_agents]
    assert sub_names == ["pantry_manager_agent", "culinary_planner_agent"]

    assert isinstance(root_agent.model, Gemini)
    assert isinstance(pantry_manager_agent.model, Gemini)
    assert isinstance(culinary_planner_agent.model, Gemini)
    assert root_agent.model.model == FAST_MODEL
    assert pantry_manager_agent.model.model == FAST_MODEL
    assert culinary_planner_agent.model.model == PLANNING_MODEL
    assert FAST_MODEL != PLANNING_MODEL


def test_app_compaction_caching_resumability_and_plugins() -> None:
    assert adk_app.events_compaction_config is not None
    assert adk_app.events_compaction_config.token_threshold == 32000
    assert adk_app.events_compaction_config.event_retention_size == 5

    assert adk_app.context_cache_config is not None
    assert adk_app.context_cache_config.min_tokens == 2048

    assert adk_app.resumability_config is not None
    assert adk_app.resumability_config.is_resumable is True

    plugin_types = {type(p) for p in adk_app.plugins}
    assert ObservabilityAuditPlugin in plugin_types
    assert ModelArmorSafetyFilterPlugin in plugin_types
    assert CulinaryPolicyGuardrailPlugin in plugin_types

    assert guarded_delete_meal_plan_tool._require_confirmation is True
    assert callable(guarded_update_pantry_tool._require_confirmation)


@pytest.mark.asyncio
async def test_async_memory_callback_runs_non_blocking_with_pii_scrubbing() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    persisted_texts: list[str] = []

    part = types.Part.from_text(
        text="My email is chef@example.com and my phone is 555-234-5678. I love Thai food."
    )
    session = SimpleNamespace(events=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    class FakeCallbackContext:
        agent_name = "meal_planner_agent"
        _invocation_context = SimpleNamespace(session=session)

        async def add_session_to_memory(self) -> None:
            started.set()
            await release.wait()
            persisted_texts.append(part.text or "")

    ctx = FakeCallbackContext()
    # Callback returns immediately without waiting for release!
    await generate_memories_callback(ctx)  # type: ignore[arg-type]
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert persisted_texts == []

    release.set()
    await asyncio.sleep(0.05)
    assert len(persisted_texts) == 1
    assert "[REDACTED_EMAIL]" in persisted_texts[0]
    assert "[REDACTED_PHONE]" in persisted_texts[0]
    assert "chef@example.com" not in persisted_texts[0]


@pytest.mark.asyncio
async def test_culinary_policy_guardrail_blocks_allergen_and_appends_safe_temp() -> None:
    plugin = CulinaryPolicyGuardrailPlugin()
    state: dict[str, Any] = {}
    inv_ctx = SimpleNamespace(session=SimpleNamespace(state=state))

    user_msg = types.Content(
        role="user",
        parts=[types.Part.from_text(text="I have a severe peanut allergy.")],
    )
    await plugin.on_user_message_callback(
        invocation_context=inv_ctx,  # type: ignore[arg-type]
        user_message=user_msg,
    )
    assert "peanut" in state["declared_allergies_list"]

    # Draft accidentally includes peanut sauce in ingredients -> intercepted
    unsafe_draft = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text="Ingredients:\n- 2 tbsp peanut butter\n- noodles")],
        )
    )
    cb_ctx = SimpleNamespace(state=state)
    intercepted = await plugin.after_model_callback(
        callback_context=cb_ctx,  # type: ignore[arg-type]
        llm_response=unsafe_draft,
    )
    assert intercepted is not None and intercepted.content and intercepted.content.parts
    assert "allergen" in (intercepted.content.parts[0].text or "").lower()

    # Draft accidentally adds crushed peanuts in a cooking step -> intercepted
    unsafe_step_draft = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text="**Instructions**\n1. Cook rice noodles.\n2. Garnish with crushed peanuts and lime."
                )
            ],
        )
    )
    step_intercepted = await plugin.after_model_callback(
        callback_context=cb_ctx,  # type: ignore[arg-type]
        llm_response=unsafe_step_draft,
    )
    assert step_intercepted is not None

    # Safe substitution prose referencing peanut alternatives -> allowed (no false positive)
    safe_sub_draft = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=(
                        "**SunButter Thai Satay-Style Noodles**\n"
                        "This dish delivers the comfort of classic Thai peanut noodles safely.\n"
                        "**Ingredients**\n"
                        "- 3 tbsp sunflower seed butter (replaces traditional peanut butter)\n"
                        "- 1 tbsp roasted sunflower seeds (for a peanut-like crunch)\n"
                        "- 1/4 cup toasted pepitas — so you won't even miss the peanuts\n"
                        "**Instructions**\n"
                        "1. Whisk sunflower seed butter with lime and soy sauce.\n"
                        "**Substitutions & Tips**\n"
                        "- **Peanut Butter:** Use sunflower seed butter.\n"
                        "- Tip: Always check labels for cross-contamination with peanuts."
                    )
                )
            ],
        )
    )
    assert (
        await plugin.after_model_callback(
            callback_context=cb_ctx,  # type: ignore[arg-type]
            llm_response=safe_sub_draft,
        )
        is None
    )

    # Dairy allergy: plant-based compounds allowed, actual dairy blocked
    dairy_state: dict[str, Any] = {"declared_allergies_list": ["dairy"]}
    dairy_ctx = SimpleNamespace(state=dairy_state)
    safe_dairy_free = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=(
                        "**Ingredients**\n"
                        "- 1 cup canned full-fat coconut milk\n"
                        "- 2 tbsp cashew cream\n"
                        "- 2 tbsp vegan cream cheese\n"
                        "- 1 tbsp vegan butter\n"
                        "**Instructions**\n"
                        "1. Pour in the milk and stir in the cream until glossy."
                    )
                )
            ],
        )
    )
    assert (
        await plugin.after_model_callback(
            callback_context=dairy_ctx,  # type: ignore[arg-type]
            llm_response=safe_dairy_free,
        )
        is None
    )
    unsafe_dairy = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text="Ingredients:\n- 1/2 cup feta cheese\n- 2 tbsp heavy cream")],
        )
    )
    dairy_blocked = await plugin.after_model_callback(
        callback_context=dairy_ctx,  # type: ignore[arg-type]
        llm_response=unsafe_dairy,
    )
    assert dairy_blocked is not None

    # Safe chicken recipe missing internal temperature -> appends 165°F reminder
    poultry_draft = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text="Instructions:\n1. Sear chicken thighs in olive oil for 10 minutes."
                )
            ],
        )
    )
    updated = await plugin.after_model_callback(
        callback_context=SimpleNamespace(state={}),  # type: ignore[arg-type]
        llm_response=poultry_draft,
    )
    assert updated is not None and updated.content and updated.content.parts
    assert "165°F" in (updated.content.parts[0].text or "")


@pytest.mark.asyncio
async def test_observability_audit_plugin_emits_intent_and_outcome_json() -> None:
    plugin = ObservabilityAuditPlugin()
    formatter = StructuredJsonFormatter()
    captured: list[dict[str, Any]] = []

    class CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(json.loads(formatter.format(record)))

    audit_logger = logging.getLogger("app.plugins.observability_audit")
    handler = CaptureHandler()
    audit_logger.addHandler(handler)
    audit_logger.setLevel(logging.INFO)
    try:
        tool = SimpleNamespace(name="update_pantry_items")
        tool_ctx = SimpleNamespace(
            agent_name="pantry_manager_agent", invocation_id="inv-123"
        )
        await plugin.before_tool_callback(
            tool=tool,  # type: ignore[arg-type]
            tool_args={"note": "contact me at user@example.com"},
            tool_context=tool_ctx,  # type: ignore[arg-type]
        )
        await plugin.after_tool_callback(
            tool=tool,  # type: ignore[arg-type]
            tool_args={},
            tool_context=tool_ctx,  # type: ignore[arg-type]
            result={"status": "success"},
        )
        cb_ctx = SimpleNamespace(agent_name="meal_planner_agent", invocation_id="inv-123")
        await plugin.before_model_callback(
            callback_context=cb_ctx,  # type: ignore[arg-type]
            llm_request=LlmRequest(model="gemini-3.8-flash", contents=[]),
        )
        await plugin.after_model_callback(
            callback_context=cb_ctx,  # type: ignore[arg-type]
            llm_response=LlmResponse(
                content=types.Content(
                    role="model", parts=[types.Part.from_text(text="Done")]
                )
            ),
        )
    finally:
        audit_logger.removeHandler(handler)

    event_types = [entry["event_type"] for entry in captured]
    assert event_types == ["tool_intent", "tool_outcome", "model_intent", "model_outcome"]
    assert captured[0]["intended_args"]["note"] == "contact me at [REDACTED_EMAIL]"
    assert captured[1]["outcome_status"] == "success"
    assert isinstance(captured[1]["latency_ms"], float)


def test_pii_redactor_scrubs_sensitive_values_and_keys() -> None:
    text = "Email alice@example.com, SSN 123-45-6789, phone 415-555-0199"
    cleaned, categories = redact_text(text)
    assert set(categories) == {"EMAIL", "SSN", "PHONE"}
    assert "alice@example.com" not in cleaned
    assert "123-45-6789" not in cleaned
    assert contains_pii("No sensitive identifiers here.") == []

    scrubbed = redact_value(
        {
            "api_key": "super-secret",
            "access_token": "secret-tok",
            "prompt_tokens": 1200,
            "output_tokens": 250,
            "item": "alice@example.com",
        }
    )
    assert scrubbed["api_key"] == "[REDACTED_SECRET]"
    assert scrubbed["access_token"] == "[REDACTED_SECRET]"
    assert scrubbed["prompt_tokens"] == 1200
    assert scrubbed["output_tokens"] == 250
    assert scrubbed["item"] == "[REDACTED_EMAIL]"


def test_secret_manager_resolution_and_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSecretClient:
        def __init__(self) -> None:
            self.requests: list[str] = []

        def access_secret_version(self, request: dict[str, str]) -> Any:
            self.requests.append(request["name"])
            return SimpleNamespace(payload=SimpleNamespace(data=b"resolved-template-id"))

    fake_client = FakeSecretClient()
    set_secret_client(fake_client)
    try:
        monkeypatch.delenv("TEST_SECRET_ENV", raising=False)
        val = get_secret(
            "my-secret",
            env_var="TEST_SECRET_ENV",
            project_id="test-project",
            required=True,
        )
        assert val == "resolved-template-id"
        assert fake_client.requests == [
            "projects/test-project/secrets/my-secret/versions/latest"
        ]

        # Env injection takes precedence over Secret Manager
        monkeypatch.setenv("TEST_SECRET_ENV", "env-override-value")
        assert (
            get_secret("my-secret", env_var="TEST_SECRET_ENV", project_id="test-project")
            == "env-override-value"
        )

        # Required missing secret fails closed
        monkeypatch.delenv("MISSING_ENV", raising=False)
        with pytest.raises(RuntimeError):
            get_secret("", env_var="MISSING_ENV", project_id="", required=True)
    finally:
        set_secret_client(None)
