"""Apply Memory Bank customization config to a deployed Agent Runtime (Part 3).

Usage:
    uv run python configure_memory_bank.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import agentplatform
from agentplatform.types import ReasoningEngineContextSpec

from app.app_utils.memory_config import memory_bank_config
from app.app_utils.structured_logging import configure_structured_logging, log_event

logger = logging.getLogger("app.configure_memory_bank")


def main() -> None:
    configure_structured_logging()
    parser = argparse.ArgumentParser(
        description="Configure Vertex AI Memory Bank topics on deployed Agent Runtime."
    )
    parser.add_argument(
        "--metadata",
        default="deployment_metadata.json",
        help="Path to deployment_metadata.json created by agents-cli deploy.",
    )
    args = parser.parse_args()

    meta_path = Path(args.metadata)
    if not meta_path.exists():
        raise SystemExit(f"Metadata file not found: {meta_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    resource_name = metadata.get("remote_agent_runtime_id") or metadata.get(
        "remote_agent_engine_id"
    )
    if not resource_name:
        raise SystemExit("No remote_agent_runtime_id found in deployment_metadata.json")

    parts = resource_name.split("/")
    project = parts[1]
    location = parts[3]

    client = agentplatform.Client(project=project, location=location)
    context_spec = ReasoningEngineContextSpec(memory_bank_config=memory_bank_config)

    log_event(
        logger,
        "memory_bank_update_start",
        "Updating Memory Bank customization config on deployed Agent Runtime.",
        location=location,
    )
    client.runtimes.update(
        name=resource_name,
        config={"context_spec": context_spec},
    )
    log_event(
        logger,
        "memory_bank_update_complete",
        "Memory Bank configuration updated successfully.",
        location=location,
    )


if __name__ == "__main__":
    main()
