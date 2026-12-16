# ambient-expense-agent

Simple ReAct agent
Agent generated with `agents-cli` version `1.18.0`

## Project Structure

```
ambient-expense-agent/
├── app/         # Core agent code
│   ├── agent.py               # Main agent logic
│   ├── fast_api_app.py        # FastAPI Backend server
│   └── app_utils/             # App utilities and helpers
├── tests/                     # Unit, integration, and load tests
├── GEMINI.md                  # AI-assisted development guide
└── pyproject.toml             # Project dependencies
```

> 💡 **Tip:** Use [Antigravity CLI](https://antigravity.google/) for AI-assisted development - project context is pre-configured in `GEMINI.md`.

## Requirements

Before you begin, ensure you have:
- **uv**: Python package manager (used for all dependency management in this project) - [Install](https://docs.astral.sh/uv/getting-started/installation/) ([add packages](https://docs.astral.sh/uv/concepts/dependencies/) with `uv add <package>`)
- **agents-cli**: Agents CLI - Install with `uv tool install google-agents-cli`
- **Google Cloud SDK**: For GCP services - [Install](https://cloud.google.com/sdk/docs/install)


## Quick Start

Install `agents-cli` and its skills if not already installed:

```bash
uvx google-agents-cli setup
```

Install required packages:

```bash
agents-cli install
```

Test the agent with a local web server:

```bash
agents-cli playground
```

You can also use features from the [ADK](https://adk.dev/) CLI with `uv run adk`.

## Commands

| Command              | Description                                                                                 |
| -------------------- | ------------------------------------------------------------------------------------------- |
| `agents-cli install` | Install dependencies using uv                                                         |
| `agents-cli playground` | Launch local development environment                                                  |
| `agents-cli lint`    | Run code quality checks                                                               |
| `agents-cli eval`    | Evaluate agent behavior (generate, grade, analyze, and more — see `agents-cli eval --help`) |
| `uv run pytest tests/unit tests/integration` | Run unit and integration tests                                                        |
| `agents-cli deploy`  | Deploy agent to Agent Runtime                                                                |
| `agents-cli publish gemini` | Register deployed agent with Gemini                                    || [A2A Inspector](https://github.com/a2aproject/a2a-inspector) | Launch A2A Protocol Inspector                                                        |

## 🛠️ Project Management

| Command | What It Does |
|---------|--------------|
| `agents-cli scaffold enhance` | Add CI/CD pipelines and Terraform infrastructure |
| `agents-cli infra cicd` | One-command setup of entire CI/CD pipeline + infrastructure |
| `agents-cli scaffold upgrade` | Auto-upgrade to latest version while preserving customizations |

---

## Development

Edit your agent logic in `app/agent.py` and test with `agents-cli playground` - it auto-reloads on save.

### Model Providers

By default, the agent uses Google Vertex AI / Gemini (`gemini-2.5-flash` for natural-language extraction and `gemini-4-hydrogen` for expense review). You can also run locally with other providers by copying `.env.example` to `.env` (commenting out the `GOOGLE_GENAI_USE_ENTERPRISE` block, or setting `LLM_PROVIDER` explicitly):

| Provider (`LLM_PROVIDER`) | Auto-detected env var | Default `FAST_MODEL` / `REVIEW_MODEL` |
| --- | --- | --- |
| `google` *(default)* | `GOOGLE_GENAI_USE_ENTERPRISE`, `GEMINI_API_KEY`, `GOOGLE_API_KEY` | `gemini-2.5-flash` / `gemini-4-hydrogen` |
| `opencode` | `OPENCODE_API_KEY` | `deepseek-v4.1-flash` / `deepseek-v4.1-flash` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` / `gpt-4o` |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-haiku-4-5` / `claude-sonnet-4-6` |
| `openrouter` | `OPENROUTER_API_KEY` | `openai/gpt-4o-mini` / `anthropic/claude-sonnet-4-6` |
| `ollama` | `OLLAMA_API_BASE` / `OLLAMA_HOST` | `llama3.2` / `llama3.2` |
| `openai-compatible` / `litellm` | `LLM_BASE_URL` | Set `LLM_MODEL` (or `FAST_MODEL` / `REVIEW_MODEL`) |

**OpenCode.ai example:**

```dotenv
OPENCODE_API_KEY=oc_sk_your-api-key-here
# Defaults to deepseek-v4.1-flash via OpenCode Go (https://opencode.ai/inference/go/openai/v1).
# For a prepaid OpenCode API balance, set OPENCODE_BASE_URL=https://opencode.ai/inference/openai/v1
# (or https://opencode.ai/inference/google when overriding to a gemini-* model).
```

When using OpenCode.ai, the agent automatically sends a custom `User-Agent` and a per-session `x-opencode-session` header. Override models for any provider with `LLM_MODEL` (shared) or `FAST_MODEL` / `REVIEW_MODEL` individually.

## Deployment

```bash
gcloud config set project <your-project-id>
agents-cli deploy
```

To add CI/CD and Terraform, run `agents-cli scaffold enhance`.
To set up your production infrastructure, run `agents-cli infra cicd`.

## Observability

Built-in telemetry exports to Cloud Trace, BigQuery, and Cloud Logging.

## A2A Inspector

This agent supports the [A2A Protocol](https://a2a-protocol.org/). Use the [A2A Inspector](https://github.com/a2aproject/a2a-inspector) to test interoperability.
See the [A2A Inspector docs](https://github.com/a2aproject/a2a-inspector) for details.
