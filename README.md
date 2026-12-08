# Agent Orchestrator (V1)

An extensible, LangGraph-powered **multi-agent gateway** built with FastAPI. It receives natural language prompts from a frontend, classifies user intent via a **Supervisor Router**, and dispatches execution to specialized pluggable agent subgraphs.

In **V1**, the orchestrator ships with a single specialist agent: **`code_analyst`**, which reviews public GitHub repositories using an isolated MCP server and returns structured Markdown code reviews.

---

## Architecture Overview

```mermaid
flowchart TD
    Frontend["Frontend / API Client"] -->|POST /api/v1/orchestrate or /api/v1/chat| FastAPI["FastAPI Gateway"]
    FastAPI -->|Invoke with thread_id| Graph["LangGraph Orchestrator"]

    subgraph OrchestratorGraph["Top-Level LangGraph"]
        Router["supervisor_router<br/>(Dynamic Intent Classifier)"]
        Fallback["fallback<br/>(Graceful Help Response)"]
        subgraph CodeAnalyst["code_analyst (Specialist Subgraph)"]
            Reason["analyst_reason<br/>(SLM / LLM)"]
            Tools["analyst_tools<br/>(MCP Executor)"]
            Reason -->|tool_calls| Tools
            Tools --> Reason
        end
    end

    Graph --> Router
    Router -->|code review intent| CodeAnalyst
    Router -->|unmatched intent| Fallback
    CodeAnalyst --> End(("END"))
    Fallback --> End

    Reason <-->|OpenAI-compatible API| SLM["Mock SLM / vLLM / DeepSeek"]
    Tools <-->|Streamable HTTP JSON-RPC (:8082)<br/>X-MCP-Readonly: true| MCP["GitHub MCP Server<br/>(Dockerfile.mcp)"]
    Graph <-->|Conversation State| Checkpointer["Redis / Memory Checkpointer"]
```

### Design Principles (Open for Extension)
1. **Plugin-based `AgentRegistry` (`app/agents/registry.py`)**: Specialist agents implement `BaseAgent` and register in `app/agents/bootstrap.py`.
2. **Zero-modification Routing**: The `supervisor_router` builds its routing prompt dynamically from `AgentRegistry`, and `app/graph/builder.py` wires every registered agent's subgraph automatically.
3. **Isolated Subgraphs**: Each specialist agent owns its own prompt, tool allow-list, and internal LangGraph loop without leaking tools into other agents.
4. **Transport-Agnostic Infrastructure**:
   - `LLMClientProtocol`: Works with `mock_slm`, vLLM, LiteLLM, DeepSeek, or OpenRouter by changing `LLM_BASE_URL`.
   - `MCPClientProtocol`: Talks natively to the official GitHub MCP Server container (`Dockerfile.mcp`, port `8082`) over Streamable HTTP JSON-RPC 2.0, enforcing `X-MCP-Readonly: true` for V1 read-only reviews and ready for per-user OAuth Bearer tokens in V2.
   - `create_checkpointer`: Switches between `memory` (local dev/tests) and `redis` (production persistence).

> **Note on V1 Public Repo Authentication (No OAuth Flow Needed):**  
> The official `ghcr.io/github/github-mcp-server` HTTP container enforces an `Authorization: Bearer <token>` header in its middleware even for public repositories. In V1, no user OAuth flow is required — just set a single minimal read-only GitHub PAT in `MCP_GITHUB_TOKEN` inside `.env`. In V2, per-user OAuth tokens passed in `metadata.github_token` automatically override it.

---

## Project Structure

```
agent_orchestrator/
├── app/
│   ├── main.py                      # FastAPI app factory, CORS, lifespan
│   ├── config.py                    # Typed Pydantic settings (.env)
│   ├── core/
│   │   ├── errors.py                # Domain exceptions & HTTP error handlers
│   │   └── logging.py               # Structured logging
│   ├── schemas/
│   │   ├── health.py                # Health response model
│   │   └── orchestrator.py          # Frontend request/response & agent catalog models
│   ├── infrastructure/
│   │   ├── checkpointer.py          # MemorySaver / AsyncRedisSaver factory
│   │   ├── llm_client.py            # Async OpenAI-compatible LLM client
│   │   └── mcp_client.py            # MCP client (REST + Streamable HTTP)
│   ├── agents/
│   │   ├── base.py                  # BaseAgent ABC & AgentMetadata
│   │   ├── registry.py              # Central AgentRegistry
│   │   ├── bootstrap.py             # Single place to register active agents
│   │   └── code_analyst/            # V1 Specialist Agent
│   │       ├── agent.py             # LangGraph subgraph (reason <-> tools)
│   │       ├── prompts.py           # Code review system prompt
│   │       └── tools.py             # Scoped tool schemas
│   ├── graph/
│   │   ├── state.py                 # Shared OrchestratorState
│   │   ├── prompts.py               # Dynamic supervisor prompt builder
│   │   ├── router_node.py           # Supervisor intent classifier
│   │   ├── fallback_node.py         # Unmatched intent responder
│   │   └── builder.py               # Compiles top-level StateGraph from registry
│   └── api/
│       ├── router.py                # Root router aggregator
│       └── v1/endpoints/
│           ├── health.py            # GET /health
│           ├── agents.py            # GET /api/v1/agents
│           └── orchestrate.py       # POST /api/v1/orchestrate & /api/v1/chat
├── tests/
│   ├── unit/                        # Registry, Router, CodeAnalyst, MCP client tests
│   └── integration/                 # End-to-end FastAPI + LangGraph tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── run.py
```

---

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
```

### 2. Install Dependencies & Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

python run.py --port 8000 --reload
```

### 3. Run with Docker Compose (with Redis Checkpointer)
```bash
docker compose up --build
```

### 4. Run Tests
```bash
pytest -v
```

---

## API Endpoints

### `GET /health`
Returns service status, active checkpointer backend, and registered agent names.

### `GET /api/v1/agents`
Returns the catalog of active agents, their capabilities, and allowed tools (for frontend discovery).

### `POST /api/v1/orchestrate` (Alias: `POST /api/v1/chat`)
Submits a user prompt to the orchestrator gateway.

**Request:**
```json
{
  "thread_id": "session-123",
  "prompt": "Review the code in https://github.com/octocat/Hello-World",
  "target_agent": null,
  "metadata": {}
}
```

**Response:**
```json
{
  "thread_id": "session-123",
  "selected_agent": "code_analyst",
  "routing_reason": "User requested a code review of a public GitHub repository.",
  "response": "## Overview\n...",
  "tool_calls_made": 1
}
```

---

## Extending with a New Agent (V2+)

Adding a new specialist agent (e.g., `test_generator` or `security_auditor`) requires **zero changes** to the router, graph builder, or API routes:

1. Create a new package under `app/agents/<your_agent>/` containing `prompts.py`, `tools.py`, and `agent.py`.
2. Subclass `BaseAgent`, define its `AgentMetadata`, and implement `build_subgraph()`.
3. Register it in `app/agents/bootstrap.py`:
   ```python
   registry.register(TestGeneratorAgent(llm_client=llm_client, mcp_client=mcp_client))
   ```

The Supervisor Router, LangGraph topology, and `GET /api/v1/agents` catalog will pick it up automatically on startup.
