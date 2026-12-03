# Meal Planner & Recipe Creator Agent (`meal-planner-agent`)

An enterprise-grade, multi-agent **Google ADK (Agent Development Kit)** application built on the **Gemini Enterprise Agent Platform** with `google-agents-cli`. It turns lists of ingredients and rough meal ideas into structured recipes, plans waste-minimizing multi-day meals, manages pantry inventory and saved recipes in **Cloud Firestore**, retains dietary preferences and allergies across sessions via **Vertex AI Memory Bank**, and enforces security, policy, and observability guardrails end to end.

---

## Architecture Highlights

- **Multi-Agent Coordinator Pattern (`app/agent.py`):**
  - `meal_planner_agent` (**Coordinator**, `gemini-3.8-flash`) — handles cross-session memory recall (`PreloadMemoryTool`), session context, and specialist routing.
  - `pantry_manager_agent` (**Fast Specialist**, `gemini-3.8-flash`) — handles Firestore pantry CRUD, saved-recipe search/save, and deterministic shopping-list diffing.
  - `culinary_planner_agent` (**Reasoning Specialist**, `gemini-3.1-pro-preview`) — handles creative recipe synthesis, strict allergen-safe substitutions, and multi-day meal plan optimization.
- **Explicit JSON Schemas & Guided Error Recovery (`app/schemas.py`, `app/tools.py`):**
  - Strict Pydantic v2 input/output models (`PantryItemUpdate`, `MealEntry`, `PantryInventoryResponse`, `ShoppingListResponse`, etc.) with structured `ToolErrorResponse` (`error_code`, `message`, `recovery_hint`).
  - User data isolation enforced server-side from `ToolContext` (never trusting LLM-supplied `user_id`).
- **Context Bloat Management & Non-Blocking Async Memory (`app/agent.py`, `app/app_utils/memory_config.py`):**
  - Token-based ADK `EventsCompactionConfig` (`token_threshold=32000`, `event_retention_size=5`, Flash summarizer) + `ContextCacheConfig`.
  - Fire-and-forget `asyncio.create_task(...)` background persistence to Vertex AI Memory Bank with PII scrubbing before storage.
- **Human-in-the-Loop (HITL) Confirmation (`app/agent.py`, `app/tools.py`):**
  - `ResumabilityConfig(is_resumable=True)` paired with `FunctionTool(..., require_confirmation=...)` on `delete_meal_plan` (always) and `update_pantry_items` (conditional on deletions or bulk updates >= 5 items).
- **Defense-in-Depth Guardrails (`app/plugins/`):**
  - `ModelArmorSafetyFilterPlugin` — regional Model Armor screening (prompt injection, jailbreak, malicious URIs, SDP, RAI) with session-poisoning scrub.
  - `CulinaryPolicyGuardrailPlugin` — runtime allergen leak check and safe internal cooking temperature enforcement (165°F / 74°C poultry; 145°F / 63°C fish).
- **Observability, Intent vs. Outcome & PII Redaction (`app/app_utils/structured_logging.py`, `app/app_utils/pii_redactor.py`, `app/plugins/observability_audit.py`):**
  - Cloud-Logging-compatible structured JSON logs with automatic PII redaction and OpenTelemetry `trace` / `spanId` correlation.
  - `ObservabilityAuditPlugin` captures `tool_intent` / `tool_outcome` and `model_intent` / `model_outcome` with latency and token telemetry.
  - Explicit OpenTelemetry spans in every Firestore tool + `otel_to_cloud=True` export to Cloud Trace.
- **Secure Secret Management (`app/app_utils/secrets.py`):**
  - Zero hardcoded keys; supports runtime secret injection (`agents-cli deploy --secrets`) and Google Cloud Secret Manager lookup.

---

## Quick Start (`agents-cli` Workflow)

### 1. Prerequisites
```bash
# Install uv and google-agents-cli
uv tool install google-agents-cli

# Authenticate Application Default Credentials
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_GCP_PROJECT_ID
```

### 2. Configure Local Environment
```bash
cd meal-planner-agent
cp .env.example .env
# Edit .env and set GOOGLE_CLOUD_PROJECT=YOUR_GCP_PROJECT_ID
agents-cli install
```

### 3. Provision Backing Infrastructure (Declarative Terraform or `gcloud`)
Declarative IaC templates live in `infra/terraform/` (APIs, Firestore `(default)` database, Model Armor template, and least-privilege Agent Identity IAM bindings):
```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Set project_id in terraform.tfvars (gitignored)
terraform init && terraform plan
# Run `terraform apply` if provisioning via Terraform, or create resources imperatively via gcloud
```

Seed sample pantry inventory and starter recipes into Firestore:
```bash
cd meal-planner-agent
uv run python seed_db.py
```

### 4. Local Development, Testing & Evaluation
```bash
# Offline unit tests (schemas, tools, HITL predicates, PII redaction, plugins, Secret Manager)
uv run pytest tests/unit -v

# Linting and spell check
uv run ruff check app seed_db.py configure_memory_bank.py tests
uv run codespell app seed_db.py configure_memory_bank.py tests

# Quick CLI smoke test & interactive playground
agents-cli run "Check my pantry and suggest a quick dinner using expiring items."
agents-cli playground

# Automated evaluation suite (core + held-out datasets)
agents-cli eval run
agents-cli eval run --dataset tests/eval/datasets/held-out-dataset.json
agents-cli eval compare artifacts/grade_results/<before>.json artifacts/grade_results/<after>.json
```

### 5. Deploy to Managed Agent Runtime (`agents-cli deploy`)
```bash
# Dry-run preflight validation
agents-cli deploy --dry-run --project YOUR_GCP_PROJECT_ID --region us-central1

# Deploy imperatively with Agent Identity (and optional Secret Manager bindings)
agents-cli deploy \
  --project YOUR_GCP_PROJECT_ID \
  --region us-central1 \
  --agent-identity \
  --secrets "MODEL_ARMOR_TEMPLATE_ID=meal-planner-guard-template-id:latest"

# Configure Memory Bank customization topics on the deployed Agent Runtime
uv run python configure_memory_bank.py

# Query the deployed endpoint
agents-cli run --url <AGENT_RUNTIME_URL> --mode adk "Suggest a peanut-free Thai dinner."
```

---

## Project Layout

```text
meal-planner-agent/
├── app/
│   ├── agent.py                     # Coordinator + Flash/Pro sub-agents, compaction, caching, HITL, async memory
│   ├── schemas.py                   # Explicit Pydantic v2 tool input/output & error schemas
│   ├── tools.py                     # Firestore tools with OTel spans, user isolation & HITL predicate
│   ├── fast_api_app.py              # Unified ADK, A2A, and Reasoning Engine FastAPI server
│   ├── app_utils/
│   │   ├── memory_config.py         # Vertex AI Memory Bank managed + custom topic config
│   │   ├── pii_redactor.py          # Active PII scrubber for logs & Memory Bank pipeline
│   │   ├── secrets.py               # Env + Google Cloud Secret Manager resolver
│   │   ├── services.py              # Shared Session, Artifact, and Memory Bank services
│   │   └── structured_logging.py    # JSON logger with OTel trace/span correlation
│   └── plugins/
│       ├── model_armor.py           # Regional Model Armor safety filter (session-poisoning defense)
│       ├── culinary_policy.py       # Runtime allergen & food-safety temperature policy guardrail
│       └── observability_audit.py   # Structured Intent vs. Outcome telemetry plugin
├── infra/terraform/                 # Parameterized declarative Terraform IaC (no hardcoded project IDs)
├── tests/
│   ├── unit/                        # Deterministic offline unit test suite
│   ├── integration/                 # Live ADK, A2A, and Reasoning Engine E2E tests
│   └── eval/                        # Golden + held-out datasets and LLM-as-judge evaluators
├── configure_memory_bank.py         # Post-deploy Memory Bank customization helper
├── seed_db.py                       # Sample Firestore pantry & recipe seeder
└── Dockerfile                       # Container definition for Agent Runtime
```
