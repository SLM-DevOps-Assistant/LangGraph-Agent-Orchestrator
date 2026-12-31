<div align="center">
  <h1>Bimo Code · LangGraph Agent Orchestrator</h1>
  <p><strong>Multi-agent coordination for software engineering, testing and DevOps</strong></p>
  <p>
    <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" />
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-007D70?style=flat-square&amp;logo=fastapi&amp;logoColor=white" />
    <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&amp;logo=langgraph&amp;logoColor=white" />
    <img alt="Pydantic" src="https://img.shields.io/badge/Pydantic-B42363?style=flat-square&amp;logo=pydantic&amp;logoColor=white" />
    <img alt="Model Context Protocol" src="https://img.shields.io/badge/MCP-232D40?style=flat-square&amp;logo=modelcontextprotocol&amp;logoColor=white" />
    <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-4169A1?style=flat-square&amp;logo=postgresql&amp;logoColor=white" />
    <img alt="Redis" src="https://img.shields.io/badge/Redis-B91C1C?style=flat-square&amp;logo=redis&amp;logoColor=white" />
    <img alt="Docker" src="https://img.shields.io/badge/Docker-1769C2?style=flat-square&amp;logo=docker&amp;logoColor=white" />
    <img alt="pytest" src="https://img.shields.io/badge/pytest-204969?style=flat-square&amp;logo=pytest&amp;logoColor=white" />
  </p>
  <p><a href="#run-locally">Quick start</a> · <a href="#architecture">Architecture</a> · <a href="#tool-reference">Tool reference</a> · <a href="#api-guide">API guide</a></p>
</div>

## Introduction

The orchestrator is the backend of [Bimo Code](https://github.com/SLM-DevOps-Assistant). It takes a developer’s request, selects one or more specialists, and connects a language model to repository data, build logs and isolated checks. Clients receive a single JSON response or a live stream of progress and results.

> “Find out why the checkout tests fail on this branch. Propose a fix, verify it and update the setup guide.”

For this request, the Code Analyst can trace the failure to a changed dependency. Test & Debug can reproduce it, overlay a candidate fix in a temporary checkout and rerun the tests. Documentation can then draft updated instructions. The developer can review the test evidence and proposed files before publishing changes.

This repository owns **routing, conversation state, permissions and the API**. The model runs behind an OpenAI-compatible endpoint, and the [sandbox](https://github.com/SLM-DevOps-Assistant/Sandbox-MCP-Server) runs repository code separately. This lets you change the serving model or test a specialist with simulated tools without changing the [chat UI](https://github.com/SLM-DevOps-Assistant/Chat-UI-Assistant).

## Contents

1. [Architecture](#architecture)
2. [Run locally](#run-locally)
3. [Specialist agents](#specialist-agents)
4. [Tool reference](#tool-reference)
5. [API guide](#api-guide)
6. [Authentication and safeguards](#authentication-and-safeguards)
7. [Automated security scans](#automated-security-scans)
8. [Configuration and deployment](#configuration-and-deployment)
9. [Development and testing](#development-and-testing)
10. [Troubleshooting](#troubleshooting)

## Architecture

```mermaid
flowchart TD
    Client["Chat UI or API client"] -->|Prompt and thread ID| API["FastAPI gateway"]
    API <-->|OAuth| Provider["GitHub or GitLab"]
    API --> Router["Supervisor"]
    Router -->|No match| Fallback["List available agents"]
    Router -->|Ordered plan| Agent
    subgraph Specialist["Active specialist · one at a time"]
        Agent["Code Analyst · Test & Debug<br/>Documentation · DevOps"]
        Agent -->|Tool request| Guard["Check tool permissions"]
        Guard -->|Allowed call| MCP["MCP client"]
        MCP -->|Filtered result| Agent
    end
    Agent <-->|Chat completions| Model["Model API"]
    MCP <--> Git["GitHub · GitLab<br/>Docker Hub"]
    MCP <--> Sandbox["Sandbox MCP"]
    Agent -->|Answer| Advance{"Advance plan"}
    Advance -->|Next specialist| Agent
    Advance -->|Done or needs auth| Final["Finalize response"]
    Fallback --> Reply["JSON or SSE"]
    Final --> Reply
```

The graph shows the interactive request path. [Automated security scans](#automated-security-scans) run in a separate worker.

### How a turn runs

1. **Prepare the request.** FastAPI validates the [request schema](app/schemas/orchestrator.py), resolves the session and loads optional project context. A project can supply a default repository, branch, instructions and knowledge files. The gateway checks the prompt before invoking the graph.
2. **Choose a plan.** A registered `target_agent` bypasses automatic routing. Otherwise the [supervisor](app/graph/router_node.py) asks the model for an ordered plan based on agent metadata. It can use keyword rules if classification fails or the model returns unstructured text. If there is no match, the fallback lists available specialists.
3. **Run one specialist.** The agent gives the model its own instructions and provider-specific tools. When the model requests a tool, the agent checks permissions, executes the call and feeds the result back into its subgraph. A tool budget limits repeated calls.
4. **Hand off or finish.** The [graph](app/graph/builder.py) increments `agent_step` and dispatches the next specialist in `agent_plan`. If a specialist needs authorization, execution stops early so the client can ask the developer to connect an account.
5. **Return the result.** The finalizer preserves a single answer or combines multiple answers under specialist headings. The gateway returns routing information, tool counts, file artifacts and any security warnings.

The [agent registry](app/agents/bootstrap.py) supplies the supervisor’s catalog, the graph’s specialist nodes and the discovery API. The same registration therefore determines both what clients can select and what the graph can execute.

### What persists

| Data | Storage | Why it matters |
| --- | --- | --- |
| Graph state keyed by `thread_id` | In-process memory or Redis | Reuse the ID for a follow-up. Memory checkpoints disappear on restart. |
| Provider OAuth tokens | Token store backed by memory or Redis | Agents resolve credentials at execution time using a user identifier. |
| Users, sessions, projects, files, threads and audit records | PostgreSQL through async SQLAlchemy | Supports shared workspaces, saved history and session revocation. |
| Monitored repositories, scan jobs and reports | PostgreSQL | The API and background worker share durable job state. |

## Run locally

### 1. Start the API

Use Python 3.11 or newer. The following commands run from the repository root in Bash. The API can start with in-memory state before you connect a model or tool server.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
python run.py --host 127.0.0.1 --port 8000 --reload
```

In a second terminal, check the service and discover the agents.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/api/v1/agents
```

Expect `status: ok` and four registered agents. These endpoints check the application and catalog. The next step exercises inference. Interactive documentation is available at [Swagger UI](http://127.0.0.1:8000/docs) and [ReDoc](http://127.0.0.1:8000/redoc).

### 2. Connect a model

Edit `.env` and restart the API. Choose an endpoint that supports chat completions and tool calls. For example, if you have imported the [Forge model](https://github.com/SLM-DevOps-Assistant/forge-slm-finetuning-benchmark) into a local Ollama instance as `forge-se-3b`, the connection settings are:

```dotenv
AUTH_MODE=none
CHECKPOINTER_BACKEND=memory
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=forge-se-3b
LLM_API_KEY=ollama
```

Use the model name and credentials accepted by your server. Tool support depends on both the model and its serving template. The sample configuration points to a separate endpoint on port 8080. Installing this Python package does not download model weights.

### 3. Send a request

This example supplies the code inline so the documentation agent can answer without a repository connection.

```bash
curl -sS http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "thread_id": "clamp-docs-01",
    "target_agent": "documentation_agent",
    "prompt": "Write a docstring and two boundary examples for def clamp(x, low, high): return max(low, min(x, high))."
  }'
```

Check `selected_agent` and `response`. Remove `target_agent` to exercise the supervisor. For repository work, configure the corresponding services below and include the repository URL and branch in the prompt or project.

## Specialist agents

### [Code Analyst](app/agents/code_analyst) · `code_analyst`

**Use for diagnosis and review.** The analyst reads files, changes, issue reports and CI logs. It can request static analysis and test runs to check an observation against the repository. Its tools are read-only.

> Review this pull request for breaking API changes. Cite each affected file and explain which existing tests cover it.

### [Test & Debug](app/agents/test_debugger) · `test_debug_agent`

**Use for reproducing and fixing failures.** This agent can establish a baseline, propose tests or source changes, and rerun the suite with those files overlaid in the sandbox. It can also file an issue or publish code and tests using an authorized account. Path checks protect workflows, credentials and unsafe paths.

> Reproduce the failing checkout test, add a regression test and compare the baseline with the patched run.

### [Documentation](app/agents/documentation) · `documentation_agent`

**Use for explanations and documentation changes.** The agent compares code and diffs with existing instructions, writes guides and API references, and can return a structured Markdown artifact for the UI’s preview. Its file tool checks that the target is a documentation path.

> Compare the configuration in this branch with the README. Draft a corrected installation section and list the settings that changed.

### [DevOps](app/agents/devops) · `devops_agent`

**Use for build and deployment configuration.** The agent can inspect failed pipelines, look up published container tags, and draft Dockerfiles, Compose files, CI workflows and Kubernetes manifests. It can validate proposed configuration before publication. DevOps writes have a dedicated approval check and a restricted set of paths.

> Check whether the base image tag exists, draft a multi-stage Dockerfile and validate it alongside the CI workflow.

## Tool reference

The [MCP client](app/infrastructure/mcp_client.py) checks each requested tool against the active specialist’s allow-list. The provider determines which schemas are offered to the model. `GET /api/v1/agents` lists the registered capabilities and tool names even when an external service is offline.

| Service | Default local address | Protocol and purpose |
| --- | --- | --- |
| GitHub MCP | `http://localhost:8082` | Streamable HTTP with JSON-RPC at `/` for GitHub repositories and Actions. |
| Sandbox MCP | `http://localhost:8083` | HTTP `POST /tools/execute` for analysis, tests, configuration checks and Trivy. |
| Integrations service | `http://localhost:8084` | HTTP `POST /tools/execute` for GitLab and public Docker Hub queries. |

### Repository and CI tools

| Task | GitHub | GitLab | Available to |
| --- | --- | --- | --- |
| Browse and search | `get_repository_tree`, `get_file_contents`, `search_code` | `gitlab_get_repository_tree`, `gitlab_get_file_contents`, `gitlab_search_code` | All four |
| Inspect commits | `get_commit` | `gitlab_get_commit` | All four |
| Review changes | `list_pull_requests`, `pull_request_read` | `gitlab_list_merge_requests`, `gitlab_get_merge_request` | All four |
| Read issues | `list_issues`, `issue_read` | `gitlab_list_issues`, `gitlab_get_issue` | All four |
| Inspect pipelines and logs | `actions_list`, `get_job_logs` | `gitlab_list_pipelines`, `gitlab_list_pipeline_jobs`, `gitlab_get_job_log` | Analyst, Test & Debug, DevOps |
| Inspect an Actions run | `actions_get` | — | Analyst |
| Create or update issues | `issue_write` | `gitlab_create_issue` (create only) | Test & Debug |
| Branch and commit a file | `create_branch`, `create_or_update_file` | `gitlab_create_branch`, `gitlab_create_or_update_file` | Documentation, Test & Debug, DevOps |
| Commit multiple files | `push_files` | `gitlab_push_files` | Test & Debug, DevOps |
| Open a review | `create_pull_request` | `gitlab_create_merge_request` | Documentation, Test & Debug, DevOps |

### Analysis, execution and artifacts

| Tool | Caller | Result |
| --- | --- | --- |
| `run_static_analysis` | Analyst | Semgrep findings, Ruff diagnostics and Lizard complexity metrics. |
| `run_repository_tests` | Analyst, Test & Debug | pytest, Maven or Gradle results with coverage where supported. |
| `verify_patch_and_tests` | Test & Debug | Test results after applying candidate files to a temporary checkout. |
| `validate_devops_configs` | DevOps | Dockerfile, workflow and infrastructure checks using Hadolint, actionlint, ShellCheck, schema checks and Semgrep. |
| `dockerhub_search_images`, `dockerhub_get_repository`, `dockerhub_list_tags` | DevOps | Public image search, repository metadata and available tags. |
| `present_document_artifact` | Documentation | A local preview object containing the file path, content and repository context. No provider write is needed. |
| `run_trivy_scan` | Scan worker | Dependency vulnerabilities, configuration findings and exposed secrets. Runs independently of the chat agents. |

## API guide

All paths below use the `/api/v1` prefix. See the [endpoint implementations](app/api/v1/endpoints) or the running service’s [OpenAPI schema](http://127.0.0.1:8000/openapi.json) for request and response details.

| Area | Routes |
| --- | --- |
| Discovery | `GET /health`, `GET /agents` |
| Chat | `POST /chat` or `POST /orchestrate`, with `/stream` available on either route |
| Sessions | `GET /auth/session`, `GET /auth/sessions`, `POST /auth/logout`, `POST /auth/logout-all` |
| OAuth | Under `/auth/github` and `/auth/gitlab` use `GET /login`, `GET /callback`, `GET /status` and `POST /disconnect` |
| Projects | `GET` and `POST /projects`, `GET`, `PATCH` and `DELETE /projects/{project_id}`, plus project file upload and deletion |
| History | `GET /threads`, `GET` and `DELETE /threads/{thread_id}`, `GET /audit` |
| Publishing | `POST /docs/commit` for documentation and `POST /changes/commit` for a group of files |
| GitHub App | `GET /github-app/status`, `/github-app/install-url`, `/github-app/callback`, `/github-app/installations` and `/github-app/installations/{installation_id}/repos` |
| Monitoring | `GET` and `POST /repos`, `GET`, `PATCH` and `DELETE /repos/{repo_id}` |
| Scan results | `POST /repos/{repo_id}/scan`, `GET /repos/{repo_id}/scans`, `GET /scans/{scan_id}` |

### Chat contract and streaming

Every turn needs a `thread_id` (1–128 characters) and a `prompt` (1–16,000 characters). Optional fields include `target_agent`, `project_id`, `user_id` and `metadata`. Keep credentials out of the prompt and metadata.

```bash
curl -N -sS http://127.0.0.1:8000/api/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"thread_id":"clamp-docs-01","prompt":"Add an example where x exceeds the upper bound."}'
```

The stream uses Server-Sent Events. Render `status` messages as progress and append `delta.content` when text is available. On `done`, use the complete response as the final result. Handle `error` separately. A tool-driven turn may emit progress before any text appears.

| Response fields | Client behavior |
| --- | --- |
| `selected_agent`, `routing_reason`, `tool_calls_made` | Explain the route and show tool activity. Multiple agent IDs can be comma-separated. |
| `thread_id`, `response`, `artifacts` | Continue the conversation, display Markdown and preview generated files. |
| `auth_required`, `auth_provider`, `auth_url` | Offer the requested provider connection, then retry the task after authorization. |
| `security_warnings` | Show advisories alongside the result so the developer can inspect affected content. |

## Authentication and safeguards

**Local access.** `AUTH_MODE=none` permits a caller-supplied user ID when there is no active session. Keep this mode on a trusted development machine. Access to private repositories and provider writes still requires suitable credentials.

**Shared access.** `AUTH_MODE=github` requires a verified session for protected operations and ignores caller-supplied identity. Configure GitHub OAuth, a stable `SESSION_SECRET`, PostgreSQL and the client origin. GitLab can be connected separately for repository access.

1. The client starts the provider’s login flow. After the developer grants access, the provider redirects to the configured callback.
2. The API exchanges the code and stores the provider token. Agents use the user identifier to resolve credentials when a tool needs them. Configure `TOKEN_ENCRYPTION_KEY` for encrypted token storage in Redis.
3. The [MCP client](app/infrastructure/mcp_client.py) enforces the agent’s tool permissions. Read calls can send `X-MCP-Readonly`. Write-capable agents also check credentials and file paths. The DevOps agent checks for explicit write intent or approval by default.
4. The [security modules](app/security) inspect prompts, redact recognizable secrets, bound untrusted tool output and check generated content. Clients should review returned artifacts and warnings before submitting a commit.

**Publication policy matters.** The UI can ask for confirmation before calling the commit endpoints. Some specialists also expose direct write tools. Use provider permissions and branch protection to enforce required reviews independently of the chat interface.

## Automated security scans

The [scanner worker](app/workers/scanner_worker.py) processes manual and scheduled GitHub scans outside the chat request. It needs PostgreSQL and a reachable sandbox. For private repositories, configure a GitHub App installation with repository read access and link its installation ID.

```bash
# Run from the same virtual environment with the API's database settings.
python -m app.workers.scanner_worker
```

- **Enroll** a GitHub repository with `POST /api/v1/repos`. Supply `repo_url` and the target `branch`. Enrollment queues an initial run by default.
- **Schedule** automatic scans every six hours by default. Change `scan_interval_minutes` or set `enabled` to false with `PATCH /api/v1/repos/{repo_id}`. Use the manual scan endpoint for an immediate check.
- **Avoid repeated work.** A scheduled run can skip execution when both the branch head and Trivy database timestamp are unchanged. The worker polls every 60 seconds and runs up to two scans concurrently by default.
- **Review changes.** The [reporter](app/services/security_reporter.py) compares findings across scans and prepares remediation guidance. It has a deterministic fallback when model advice is unavailable.

## Configuration and deployment

Start with [`.env.example`](.env.example). The complete settings and validation rules live in [`app/config.py`](app/config.py). Restart the affected API and worker processes after changing their environment.

| Concern | Settings |
| --- | --- |
| Model | `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT_SECONDS` |
| Tool servers | `MCP_SERVER_URL`, `SANDBOX_MCP_URL`, `INTEGRATIONS_MCP_URL` and their corresponding timeouts |
| Tool limits | `MAX_TOOL_CALLS_PER_RUN` is 12 in the example file. `SECURITY_MAX_UNTRUSTED_TOOL_CHARS` defaults to 32,000. |
| Persistence | `CHECKPOINTER_BACKEND=memory` or `redis`, `REDIS_URL`, `DATABASE_URL` using `postgresql+asyncpg://` |
| Browser and sessions | `FRONTEND_URL`, `CORS_ORIGINS`, `AUTH_MODE`, `SESSION_SECRET`, `TOKEN_ENCRYPTION_KEY` |
| OAuth | Set the `GITHUB_OAUTH_` or `GITLAB_OAUTH_` client ID, secret, callback URL and scopes. Register the same callback with the provider. |
| Scan access | `GITHUB_APP_ID`, `GITHUB_APP_SLUG`, `GITHUB_APP_PRIVATE_KEY`, `GITHUB_APP_CALLBACK_URL` |
| Worker | `SCANNER_ENABLED`, `SCANNER_POLL_INTERVAL_SECONDS`, `SCANNER_MAX_CONCURRENT`, `SCANNER_MAX_REPOS_PER_USER` |

### Docker Compose

The [Compose file](docker-compose.yml) builds from sibling directories. Verify that `../Chat-UI-Assistant`, `../Sandbox-MCP-Server` and `../SLM-Mock` exist with those exact names. Compose uses the bundled inference service address internally. GitLab and Docker Hub require a separately reachable integrations service.

| Command | Effect |
| --- | --- |
| `make up` | Build and start the default stack with Redis. |
| `make up-github` | Enable GitHub authentication, PostgreSQL and the scanner worker. Configure OAuth and session secrets first. |
| `make ps` / `make logs` | Inspect service state or follow recent logs. |
| `make down` | Stop the stack and preserve named volumes. |

## Development and testing

| Directory | Responsibility |
| --- | --- |
| [app/api](app/api) and [app/schemas](app/schemas) | HTTP endpoints and Pydantic contracts |
| [app/graph](app/graph) | Shared state, routing, handoffs and final response assembly |
| [app/agents](app/agents) | Specialist subgraphs, prompts, tool schemas, project context and artifacts |
| [app/infrastructure](app/infrastructure) | Model and tool clients, streaming, persistence and provider credentials |
| [app/core](app/core) and [app/security](app/security) | Sessions, errors, logging and content checks |
| [app/services](app/services) and [app/workers](app/workers) | Scan scheduling, execution and reporting |

With the virtual environment active, run the same lint checks as CI and the full test suite, including the security tests.

```bash
python -m pip install -r requirements-dev.txt
ruff check app tests
python -m pytest -q --cov=app --cov-report=term-missing
```

The [integration tests](tests/integration/test_api.py) inject simulated model and tool clients to exercise routing, handoffs and commits without touching a real repository. [Unit tests](tests/unit) cover specialist behavior, storage and provider adapters. The [security suite](tests/security) checks the safeguards. The [CI workflow](.github/workflows/ci.yml) also builds the service image.

### Add a specialist

1. Implement [`BaseAgent`](app/agents/base.py) with unique metadata, routing examples, a minimal tool allow-list and a compiled `build_subgraph()`.
2. Register the specialist in [`bootstrap.py`](app/agents/bootstrap.py). The graph builder wires registered subgraphs automatically.
3. For a new external tool, define the provider schema and dispatch path, check permissions and add a readable [streaming status](app/infrastructure/streaming.py).
4. Test explicit selection, automatic routing, denied calls, missing credentials and handoff behavior. Check that `GET /api/v1/agents` exposes the expected tool set.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Health succeeds but chat fails | Verify the configured model ID, base URL and chat completion support from the API process. Inside a container, `localhost` refers to that container. |
| `404 AgentNotFoundError` | Copy the exact ID from `GET /api/v1/agents`. The Test & Debug ID is `test_debug_agent`. |
| Agent returns `auth_required` | Connect the named provider and confirm the account can access the requested repository. |
| A tool appears in the catalog but fails | Check the matching service URL and provider. A registered tool can still have an unreachable backend. |
| History disappears after restarting | Use Redis for checkpoints and configure PostgreSQL for durable application history. |
| A scan stays queued | Check the worker logs, shared database URL, `SCANNER_ENABLED` and sandbox connectivity. |
