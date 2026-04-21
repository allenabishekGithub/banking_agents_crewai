# banking_agents_crewai

# Banking AI Multi-Agent System

A modular, OOP-based multi-agent banking customer support system built with **CrewAI**, **FastAPI**, and **OpenAI GPT**.

## Architecture

```
main.py  (entry point — wires object graph, runs uvicorn in daemon thread)
  │
  ├─► AppConfig           (core/config.py — singleton: API key, model, history)
  │
  ├─► PolicyStore          (core/policy_store.py — load/save/format/CRUD policies.json)
  │
  ├─► CrewManager          (crew_manager.py — imports & instantiates all 4 agents)
  │     │
  │     ├─► IntentClassifierAgent   (agents/intent_classifier.py)
  │     ├─► PolicyAdvisorAgent      (agents/policy_advisor.py)
  │     ├─► ResponseDrafterAgent    (agents/response_drafter.py)
  │     └─► RiskManagerAgent        (agents/risk_manager.py)
  │           │
  │           └── all inherit from BaseAgent (agents/base_agent.py — ABC)
  │
  └─► APIServer            (api_server.py — FastAPI class, all REST routes)
        │
        └─► static/index.html  (Web UI with chat + policy manager)
```

### Object Graph & Threading

```python
# main.py builds the full dependency chain:
config       = AppConfig()
policy_store = PolicyStore(path="app/policies.json")
crew_manager = CrewManager(config, policy_store)   # ← agents instantiated here
api_server   = APIServer(config, policy_store, crew_manager, static_dir="static")

# Then launches uvicorn in a daemon thread:
threading.Thread(target=uvicorn.run, args=(api_server.app,), daemon=True).start()
```

### Agent Pipeline

```
Customer Message
       │
       ▼
 IntentClassifierAgent    →  FRAUD / TRANSACTION / LOAN / CARD / GENERAL
       │
       ▼
 PolicyAdvisorAgent       →  Cites rule IDs (FRD-001-A, TXN-001-C, etc.)
       │
       ▼
 ResponseDrafterAgent     →  Customer-facing response following guidelines
       │
       ▼
 RiskManagerAgent         →  Risk level + escalation decision
       │
       ▼
 Final Response
```

## Quick Start

```bash
cd banking-agents
bash start.sh
```

Open **http://localhost:8000** → enter your OpenAI API key when prompted.

Or via environment variable:

```bash
export OPENAI_API_KEY="sk-..."
python3 main.py
```

## Project Structure

```
banking-agents/
├── main.py                          # Entry point: object graph + threaded server
├── start.sh                         # Install deps + launch
├── requirements.txt
│
├── app/
│   ├── __init__.py
│   ├── api_server.py                # APIServer class (FastAPI + all routes)
│   ├── crew_manager.py              # CrewManager (orchestrates agent pipeline)
│   ├── policies.json                # Banking policy knowledge base
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py                # AppConfig (API key, model, history — thread-safe)
│   │   ├── models.py                # Pydantic request/response models
│   │   └── policy_store.py          # PolicyStore (load/save/format/CRUD — thread-safe)
│   │
│   └── agents/
│       ├── __init__.py
│       ├── base_agent.py            # BaseAgent ABC (_build_agent, build_task)
│       ├── intent_classifier.py     # IntentClassifierAgent(BaseAgent)
│       ├── policy_advisor.py        # PolicyAdvisorAgent(BaseAgent)
│       ├── response_drafter.py      # ResponseDrafterAgent(BaseAgent)
│       └── risk_manager.py          # RiskManagerAgent(BaseAgent)
│
└── static/
    └── index.html                   # Web UI (chat + policy editor)
```

## OOP Design

### BaseAgent (Abstract Base Class)

Every agent inherits from `BaseAgent` and implements two methods:

```python
class BaseAgent(ABC):
    def __init__(self, llm: LLM, policy_store: PolicyStore):
        self._agent = self._build_agent()   # called at construction time

    @abstractmethod
    def _build_agent(self) -> Agent:
        """Return a crewai.Agent with role, goal, backstory, and policies."""

    @abstractmethod
    def build_task(self, message, customer_id, context) -> Task:
        """Return a crewai.Task for a specific customer message."""
```

### CrewManager

The manager imports all agent classes and instantiates them in its constructor:

```python
class CrewManager:
    def __init__(self, config: AppConfig, policy_store: PolicyStore):
        llm = config.build_llm()
        self._agents = {
            "classifier": IntentClassifierAgent(llm, policy_store),
            "policy":     PolicyAdvisorAgent(llm, policy_store),
            "drafter":    ResponseDrafterAgent(llm, policy_store),
            "risk":       RiskManagerAgent(llm, policy_store),
        }

    def process_message(self, message, customer_id) -> dict:
        # Build tasks → assemble Crew → kickoff → parse results
```

Agents are lazily rebuilt if the LLM configuration changes (different API key or model).

### APIServer

Wraps FastAPI in a class that receives all dependencies via constructor injection:

```python
class APIServer:
    def __init__(self, config, policy_store, crew_manager, static_dir):
        self.app = FastAPI(...)
        self._register_routes()   # all endpoints defined here
        self._mount_static()
```

## API Endpoints

### Core

| Method   | Endpoint            | Description                    |
|----------|---------------------|--------------------------------|
| `GET`    | `/api/health`       | Health check & system status   |
| `POST`   | `/api/configure`    | Set OpenAI API key and model   |
| `GET`    | `/api/config/status` | Check configuration status    |
| `POST`   | `/api/process`      | Process a customer message     |
| `GET`    | `/api/agents`       | List all agents and roles      |
| `GET`    | `/api/history`      | Conversation history           |
| `DELETE` | `/api/history`      | Clear history                  |

### Policy Management

| Method   | Endpoint                              | Description            |
|----------|---------------------------------------|------------------------|
| `GET`    | `/api/policies`                       | Full knowledge base    |
| `GET`    | `/api/policies/{category}`            | Category policies      |
| `POST`   | `/api/policies/rules`                 | Add or update a rule   |
| `DELETE` | `/api/policies/rules/{cat}/{id}`      | Delete a rule          |
| `POST`   | `/api/policies/global`                | Add a global rule      |
| `PUT`    | `/api/policies/reload`                | Reload from disk       |

## Adding a New Agent

1. Create `app/agents/my_new_agent.py`:

```python
from app.agents.base_agent import BaseAgent

class MyNewAgent(BaseAgent):
    NAME = "My New Agent"
    ICON = "🆕"
    DESCRIPTION = "Does something new"

    def _build_agent(self) -> Agent:
        return Agent(role=..., goal=..., backstory=..., llm=self._llm, ...)

    def build_task(self, message, customer_id=None, context=None) -> Task:
        return Task(description=..., agent=self._agent, context=context or [])
```

2. Import it in `app/agents/__init__.py`
3. Add it to `CrewManager.__init__` and wire it into the task chain in `process_message()`
