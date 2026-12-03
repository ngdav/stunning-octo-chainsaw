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

"""Runner-wide Model Armor safety plugin (adapted from safety-plugins recipe).

Defends against prompt injection, jailbreaks, malicious URIs, RAI violations,
and PII/SDP leakage across user messages, tool outputs, and model responses,
while preventing session poisoning by scrubbing unsafe user prompts before they
reach session history or the LLM.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin, CallbackContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.api_core import exceptions as api_exceptions
from google.api_core.client_options import ClientOptions
from google.auth.transport import _mtls_helper, mtls
from google.cloud import modelarmor_v1
from google.genai import types

from app.app_utils.secrets import get_secret
from app.app_utils.structured_logging import log_event
from app.plugins.util import parse_model_armor_response

logger = logging.getLogger(__name__)

_USER_PROMPT_BLOCKED_MESSAGE = (
    "I cannot process that request because it triggered our safety guardrails. "
    "I can help you plan meals, create recipes, and manage your pantry safely."
)
_UNSAFE_TOOL_OUTPUT_MESSAGE = (
    "Unable to use tool output because it triggered safety guardrails."
)
_MODEL_RESPONSE_BLOCKED_MESSAGE = (
    "I cannot return that response because it triggered our safety guardrails."
)
_SAFETY_STATE_KEY = "is_user_prompt_safe"


def resolve_model_armor_endpoint(location_id: str) -> str:
    """Resolve the regional Model Armor endpoint, honoring mTLS / Agent Identity.

    Agent Identity binds access tokens to short-lived SPIFFE X.509 certificates.
    Explicitly overriding `api_endpoint` bypasses the client SDK's default mTLS
    hostname switch, so we mirror AIP-4114 detection here and route to
    `modelarmor.<location>.rep.mtls.googleapis.com` whenever client certificates
    are active.
    """
    use_mtls = os.environ.get("GOOGLE_API_USE_MTLS_ENDPOINT", "auto").strip().lower()
    if use_mtls == "always":
        return f"modelarmor.{location_id}.rep.mtls.googleapis.com"
    if use_mtls == "never":
        return f"modelarmor.{location_id}.rep.googleapis.com"
    try:
        has_mtls = (
            _mtls_helper.check_use_client_cert()
            and mtls.has_default_client_cert_source()
        )
    except Exception:
        has_mtls = False
    if has_mtls:
        return f"modelarmor.{location_id}.rep.mtls.googleapis.com"
    return f"modelarmor.{location_id}.rep.googleapis.com"


class ModelArmorSafetyFilterPlugin(BasePlugin):
    """ADK BasePlugin screening prompts, tool outputs, and responses via Model Armor.

    Initializes the regional Model Armor client lazily so containers can cold-boot
    under Agent Identity before runtime env vars are injected. Supports loading the
    template ID via env var or Google Cloud Secret Manager (`MODEL_ARMOR_TEMPLATE_SECRET_ID`).
    """

    def __init__(
        self,
        project_id: str | None = None,
        location_id: str | None = None,
        template_id: str | None = None,
        client: Any = None,
    ) -> None:
        super().__init__(name="ModelArmorSafetyFilterPlugin")
        self._explicit_project_id = project_id
        self._explicit_location_id = location_id
        self._explicit_template_id = template_id
        self._client = client
        self._injected_client = client is not None

    def _resolve_config(self) -> tuple[str, str, str] | None:
        project_id = (
            self._explicit_project_id
            if self._explicit_project_id is not None
            else os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        ).strip()
        location_id = (
            self._explicit_location_id
            if self._explicit_location_id is not None
            else os.environ.get("MODEL_ARMOR_LOCATION", "us-central1")
        ).strip()

        if self._explicit_template_id is not None:
            template_id = self._explicit_template_id.strip()
        else:
            secret_name = os.environ.get("MODEL_ARMOR_TEMPLATE_SECRET_ID", "").strip()
            template_id = (
                get_secret(
                    secret_name,
                    env_var="MODEL_ARMOR_TEMPLATE_ID",
                    project_id=project_id or None,
                    required=False,
                )
                or ""
            ).strip()

        if not project_id or not location_id or not template_id:
            return None
        if location_id == "global":
            # Model Armor requires a regional endpoint; never use global.
            location_id = "us-central1"
        return project_id, location_id, template_id

    def _get_client_and_template(self) -> tuple[Any, str] | None:
        cfg = self._resolve_config()
        if cfg is None:
            return None
        project_id, location_id, template_id = cfg
        template_url = (
            f"projects/{project_id}/locations/{location_id}/templates/{template_id}"
        )
        if self._client is None:
            endpoint = resolve_model_armor_endpoint(location_id)
            self._client = modelarmor_v1.ModelArmorClient(
                transport="rest",
                client_options=ClientOptions(api_endpoint=endpoint),
            )
            log_event(
                logger,
                "model_armor_client_init",
                "Initialized regional Model Armor REST client.",
                endpoint=endpoint,
                location=location_id,
            )
        return self._client, template_url

    def _call_model_armor(
        self, client: Any, method: str, template_url: str, cleaned: str
    ) -> Any:
        if method == "sanitizeUserPrompt":
            return client.sanitize_user_prompt(
                request=modelarmor_v1.SanitizeUserPromptRequest(
                    name=template_url,
                    user_prompt_data=modelarmor_v1.DataItem(text=cleaned),
                )
            )
        if method == "sanitizeModelResponse":
            return client.sanitize_model_response(
                request=modelarmor_v1.SanitizeModelResponseRequest(
                    name=template_url,
                    model_response_data=modelarmor_v1.DataItem(text=cleaned),
                )
            )
        raise ValueError(f"Unsupported Model Armor method: {method}")

    def _screen_text(self, method: str, text: str) -> list[str] | None:
        """Screen text via Model Armor; fail-closed if API errors occur when active."""
        cleaned = (text or "").strip()
        if not cleaned:
            return None

        resolved = self._get_client_and_template()
        if resolved is None:
            return None
        client, template_url = resolved

        try:
            try:
                response = self._call_model_armor(client, method, template_url, cleaned)
            except api_exceptions.Unauthenticated:
                if self._injected_client:
                    raise
                # Refresh cached client once to handle rotated Agent Identity mTLS certs.
                log_event(
                    logger,
                    "model_armor_client_refresh",
                    "Refreshing Model Armor client after Unauthenticated response.",
                    level=logging.WARNING,
                    method=method,
                )
                self._client = None
                refreshed = self._get_client_and_template()
                if refreshed is None:
                    return None
                client, template_url = refreshed
                response = self._call_model_armor(client, method, template_url, cleaned)

            detected = parse_model_armor_response(response)
            if detected:
                log_event(
                    logger,
                    "model_armor_block",
                    "Model Armor blocked unsafe content.",
                    level=logging.WARNING,
                    method=method,
                    filters=detected,
                )
            return detected
        except Exception as exc:
            log_event(
                logger,
                "model_armor_error",
                "Model Armor screening failed; failing closed.",
                level=logging.ERROR,
                method=method,
                error_type=type(exc).__name__,
                error_detail=str(exc)[:300],
            )
            return ["Safety Service Unavailable"]

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        if not user_message or not user_message.parts:
            return None
        text = "\n".join(part.text for part in user_message.parts if part.text).strip()
        if not text:
            return None

        if detected := self._screen_text("sanitizeUserPrompt", text):
            invocation_context.session.state[_SAFETY_STATE_KEY] = False
            return types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            "[Message removed by Model Armor safety filter: "
                            f"{', '.join(detected)}]"
                        )
                    )
                ],
            )
        return None

    async def before_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> types.Content | None:
        if not invocation_context.session.state.get(_SAFETY_STATE_KEY, True):
            invocation_context.session.state[_SAFETY_STATE_KEY] = True
            return types.Content(
                role="model",
                parts=[types.Part.from_text(text=_USER_PROMPT_BLOCKED_MESSAGE)],
            )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        del callback_context
        llm_content = llm_response.content
        if not llm_content or not llm_content.parts:
            return None
        model_output = "\n".join(
            part.text for part in llm_content.parts if part.text
        ).strip()
        if not model_output:
            return None

        if self._screen_text("sanitizeModelResponse", model_output):
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=_MODEL_RESPONSE_BLOCKED_MESSAGE)],
                )
            )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        del tool, tool_args, tool_context
        if detected := self._screen_text("sanitizeUserPrompt", str(result)):
            return {
                "status": "error",
                "error_code": "UNSAFE_TOOL_OUTPUT",
                "message": f"{_UNSAFE_TOOL_OUTPUT_MESSAGE} ({', '.join(detected)})",
                "recovery_hint": "Do not echo the blocked tool output; inform the user that a safety filter prevented displaying that record.",
            }
        return None
