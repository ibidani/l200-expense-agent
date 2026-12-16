# Ambient Expense Agent (ADK 2.0 Graph Workflow)

An event-driven **ADK 2.0** graph-based expense processing agent built for **Vertex AI Agent Runtime** (with A2A, REST/SSE, and Pub/Sub/Eventarc trigger endpoints). Low-risk expenses under \$100 are deterministically auto-approved in code, while high-value or anomalous submissions route through a guarded LLM review stage and pause via `RequestInput` for human-in-the-loop (HITL) sign-off.

## Workflow Architecture

```mermaid
flowchart LR
    START(["START (Pub/Sub, JSON, or Text)"]) --> P["parse_expense_email (JSON / FAST_MODEL)"]
    P --> R{"route_by_amount ($100 threshold & fail-closed)"}
    R -- "AUTO_APPROVE (0 < amount < $100, clean)" --> A["auto_approve (Structured INFO Log)"]
    R -- "NEEDS_REVIEW (amount >= $100, <= 0, or parse_warning)" --> G["review_agent (Guardrail + REVIEW_MODEL)"]
    G --> T["emit_expense_alert (Redacted WARNING Log)"]
    G --> H["request_approval (HITL RequestInput Pause)"]
    H -- "Manager Resume (FunctionResponse)" --> D["process_decision (Strict Affirmative Check)"]
```

## Key Capabilities

### 1. Hybrid Deterministic + Dual-Model Routing (`app/agent.py`)
- **Zero-LLM Fast Path**: Structured JSON and base64-encoded Pub/Sub envelopes are decoded and validated directly against the Pydantic `ExpenseData` schema without invoking an LLM.
- **`FAST_MODEL` Extraction (`gemini-2.5-flash`)**: Unstructured natural-language inputs (for example, `"I want to expense 30kUSD. Its for personal use."`) are converted into `ExpenseData` via `google.genai.Client` (`response_mime_type="application/json"`, `response_schema=ExpenseData`), cached with `@functools.cache`.
- **`REVIEW_MODEL` Analysis (`gemini-4-hydrogen`)**: Invoked only on the `NEEDS_REVIEW` branch to evaluate policy violations, call `emit_expense_alert`, and produce a structured risk summary.
- **Fail-Closed Routing**: Any extraction failure, missing/invalid field, or non-positive amount (`amount <= 0`) attaches `parse_warning` (preserved on `ExpenseData`) and forces `route_by_amount` to `NEEDS_REVIEW`—never `AUTO_APPROVE`.

### 2. Resumable Human-in-the-Loop Approval
- Configured with `App(..., resumability_config=ResumabilityConfig(is_resumable=True))` and `Event(state={"expense_data": ...})` so state persists across stateless container instances via `VertexAiSessionService` on Agent Runtime.
- `request_approval` yields ADK 2.0's `RequestInput` (`adk_request_input`), pausing execution without holding upstream Pub/Sub ack deadlines.
- `process_decision` enforces an explicit affirmative allowlist (`"approve"`, `"approved"`, `"yes"`, `"y"`, `"true"`, or `{"confirmed": true}`) so negated or ambiguous replies (`"disapprove"`, `"not approved"`, `"do not approve"`) always fail closed to `"rejected"`.

### 3. PII Redaction & Prompt-Injection Guardrails (`app/guardrails.py`)
- **`redact_pii`**: Masks email addresses (`alice@example.com` → `a***@example.com`), SSNs (`***-**-****`), and 13–19 digit payment card numbers (`[REDACTED-CARD]`).
- **`log_structured`**: Emits single-line structured JSON via Python's `logging.Logger` with automatic recursive PII redaction across messages and fields (compatible with Cloud Logging `jsonPayload`).
- **`screen_prompt_injection` (`before_model_callback`)**: Screens incoming `review_agent` prompts for instruction-override patterns (`"ignore previous instructions"`, `"system override"`, `"auto-approve regardless"`) and short-circuits the LLM call with a high-risk escalation review.

### 4. Serving Surfaces & Terraform IaC
- **FastAPI + A2A + Triggers (`app/fast_api_app.py`)**: Serves ADK REST/SSE (`/run`, `/run_sse`), A2A v1.0 & v0.3 (`/a2a/app/.well-known/agent-card.json`), Agent Runtime `:query`/`:streamQuery` (`app/app_utils/reasoning_engine_adapter.py`), and `/apps/app/trigger/pubsub` with subscription-path normalization.
- **Terraform (`deployment/terraform/single-project/`)**: Provisions the Vertex AI Reasoning Engine (`service.tf`), least-privilege Agent Identity / IAM bindings (`iam.tf`), GCS artifact/log storage (`storage.tf`), and Cloud Trace / BigQuery telemetry (`telemetry.tf`).

## Project Layout

```text
├── app/
│   ├── agent.py                 # ADK 2.0 Workflow, dual-model extraction & HITL nodes
│   ├── guardrails.py            # PII redaction, structured logger & injection callback
│   ├── tools.py                 # emit_expense_alert tool with guided error dicts
│   ├── fast_api_app.py          # FastAPI, A2A & Pub/Sub trigger entrypoint
│   └── app_utils/               # Session/artifact services, A2A & Agent Runtime adapters
├── deployment/terraform/        # Single-project Terraform IaC for GCP Agent Runtime
├── tests/
│   ├── unit/test_agent_unit.py  # Fast offline unit tests (35 cases, zero network)
│   ├── integration/             # Runner stream & live server E2E tests
│   └── eval/                    # LLM-as-judge eval config (threshold >= 4.0) & dataset
└── .github/workflows/ci.yml     # GitHub Actions lint + test pipeline
```

## Local Setup, Testing & Evaluation

```bash
# 1. Install dependencies (including lint and eval extras)
uv sync --extra lint --extra eval

# 2. Configure environment for local LLM/eval runs (optional for offline unit tests)
cp .env.example .env
# Set GOOGLE_CLOUD_PROJECT=your-project-id (or GEMINI_API_KEY) in .env

# 3. Run linter and offline unit + integration tests
uv run ruff check .
uv run pytest tests/unit tests/integration/test_agent.py

# 4. Run LLM-as-judge evaluation suite (gated at custom_response_quality >= 4)
uv tool run --from google-agents-cli agents-cli eval run

# 5. Dry-run preflight & deploy to Vertex AI Agent Runtime
uv tool run --from google-agents-cli agents-cli deploy --dry-run --project your-project-id --region us-west1
uv tool run --from google-agents-cli agents-cli deploy --project your-project-id --region us-west1
```
