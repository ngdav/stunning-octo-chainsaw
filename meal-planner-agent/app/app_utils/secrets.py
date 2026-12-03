"""Secure secret resolution backed by environment injection and GCP Secret Manager.

Production deployments should inject secrets via ``agents-cli deploy --secrets``
or reference secrets stored in Google Cloud Secret Manager. Secret values are
never logged or hardcoded in source files.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any

from google.cloud import secretmanager

from app.app_utils.structured_logging import log_event

logger = logging.getLogger(__name__)

_secret_client: Any = None


def _get_secret_client() -> Any:
    global _secret_client
    if _secret_client is None:
        _secret_client = secretmanager.SecretManagerServiceClient()
    return _secret_client


def set_secret_client(client: Any) -> None:
    """Override the Secret Manager client (for offline unit tests)."""
    global _secret_client
    _secret_client = client
    _fetch_from_secret_manager.cache_clear()


@functools.lru_cache(maxsize=64)
def _fetch_from_secret_manager(
    project_id: str, secret_id: str, version: str
) -> str:
    resource_name = (
        f"projects/{project_id}/secrets/{secret_id}/versions/{version}"
    )
    client = _get_secret_client()
    response = client.access_secret_version(request={"name": resource_name})
    return response.payload.data.decode("utf-8").strip()


def get_secret(
    secret_id: str,
    *,
    env_var: str | None = None,
    project_id: str | None = None,
    version: str = "latest",
    required: bool = False,
) -> str | None:
    """Resolve a configuration secret from runtime env injection or Secret Manager.

    Args:
        secret_id: Secret name in Google Cloud Secret Manager (or empty to check env only).
        env_var: Optional environment variable injected at deploy time (e.g. via
            ``agents-cli deploy --secrets ENV=SECRET_ID``). Checked first.
        project_id: GCP project ID hosting Secret Manager; defaults to GOOGLE_CLOUD_PROJECT.
        version: Secret version (defaults to ``"latest"``).
        required: If True, raise RuntimeError when the secret cannot be resolved (fail closed).

    Returns:
        The resolved secret string, or None if optional and unavailable.
    """
    if env_var:
        injected = os.environ.get(env_var, "").strip()
        if injected:
            return injected

    resolved_project = (
        project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    ).strip()
    resolved_secret = secret_id.strip()

    if resolved_project and resolved_secret:
        try:
            value = _fetch_from_secret_manager(
                resolved_project, resolved_secret, version
            )
            log_event(
                logger,
                "secret_resolved",
                "Resolved secret from Secret Manager.",
                secret_id=resolved_secret,
                version=version,
            )
            return value
        except Exception as exc:
            log_event(
                logger,
                "secret_resolution_error",
                "Failed to access Secret Manager secret.",
                level=logging.ERROR,
                secret_id=resolved_secret,
                error_type=type(exc).__name__,
            )
            if required:
                raise RuntimeError(
                    f"Required secret '{resolved_secret}' could not be retrieved."
                ) from exc
            return None

    if required:
        raise RuntimeError(
            f"Required secret '{resolved_secret or env_var}' is not configured."
        )
    return None
