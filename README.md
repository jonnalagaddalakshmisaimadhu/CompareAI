# CompareAI — Intelligent Multi-Agent Product Comparison System

CompareAI is an evidence-grounded, multi-agent product comparison dashboard built with **LangGraph**, **LangChain**, **Tavily Search**, and **Streamlit**. Instead of relying on unverified LLM memory, it fetches live web evidence in parallel, verifies every extracted claim verbatim against retrieved snippets, and generates a side-by-side comparison report with clickable source citations.

---

## 1. Project Idea & Problem Statement

- **The Problem:** Online product research often mixes model variants, outdated prices, conflicting specifications, and subjective reviews—while standard AI chatbots frequently hallucinate numbers, specs, or URLs.
- **The Solution:** CompareAI separates **search**, **fact extraction**, **customer feedback analysis**, and **decision synthesis** into an orchestrated 3-agent LangGraph pipeline backed by strict Pydantic grounding checks:
  - **Zero-Hallucination Extraction:** Every extracted fact (`brand`, `model`, `price`, `specification`, `feature`, `advantage`, `disadvantage`, `problem`, `satisfaction`) is verified locally against the retrieved Tavily snippet before receiving a source URL.
  - **Multi-Model Flexibility:** Supports local **Ollama** (`qwen2.5`), **Groq** (`openai/gpt-oss-120b`), and **Google Gemini** (`gemini-3.1-flash-lite`) via a unified `LLM_PROVIDER` switch.
  - **Transparent Decision & UI:** Displays a live circular `%` progress loader and bottom progress bar during execution, Left vs. Right product match `%` scorecards, bulleted recommendations, aligned side-by-side spec tables, Left/Right best-by-use-case cards, and clickable `[1]` source citations.

---

## 2. Multi-Model & Multi-Agent Workflow Diagram

```mermaid
flowchart TD
    UI["Streamlit Form (Product A, Product B, Budget, Preference)"] --> VAL["Input Validation (ComparisonRequest)"]
    VAL --> FORK["LangGraph Parallel Fan-Out"]

    FORK --> R["Agent 1: Product Research Agent"]
    FORK --> V["Agent 2: Customer Review Agent"]

    R -->|"2 Tavily Queries"| T1["Tavily Search API (Specs, Features, Prices)"]
    V -->|"2 Tavily Queries"| T2["Tavily Search API (Reviews, Rating, Pros, Cons)"]

    T1 --> MR["Provider Router (Ollama / Groq / Gemini)"]
    T2 --> MR

    MR --> VF1["Local Verifier (verified_fact + Source URL Binding)"]
    MR --> VF2["Local Verifier (verified_fact + Source URL Binding)"]

    VF1 -->|"Validated ResearchResult"| JOIN["LangGraph Join Gate"]
    VF2 -->|"Validated ReviewResult"| JOIN

    JOIN -->|"Both Branches Succeeded"| D["Agent 3: Decision Agent"]
    D --> MR2["Provider Router (Ollama / Groq / Gemini)"]
    MR2 --> OUT["Grounding & Citation Validator (ComparisonResult)"]
    OUT --> DASH["Streamlit Report (Match % Cards, Bullets, Specs, Reviews, Use Cases, Sources)"]
```

---

## 3. Implementation Architecture & Tech Stack Diagram

```mermaid
flowchart LR
    subgraph L1["Presentation Layer"]
        ST["Streamlit 1.68.0 (app.py, ui/report.py, .streamlit/config.toml)"]
    end

    subgraph L2["Orchestration & State Layer"]
        LG["LangGraph 1.2.15 StateGraph (workflow/graph.py, workflow/state.py)"]
    end

    subgraph L3["Agent & Verification Layer"]
        AG["Research, Review & Decision Agents (agents/*.py)"]
        PD["Pydantic 2.14.1 Schemas & Validators (schemas/output_schema.py)"]
    end

    subgraph L4["Model & Search Providers"]
        LC["LangChain Core 1.8.5 Structured Output"]
        OL["Ollama (langchain-ollama 1.1.0)"]
        GQ["Groq (langchain-groq 1.1.3)"]
        GM["Gemini (langchain-google-genai 4.5.4)"]
        TV["Tavily Search REST API (httpx 0.28.1)"]
    end

    subgraph L5["Config & Quality"]
        ENV["python-dotenv 1.2.4 (config.py)"]
        PT["Pytest 9.1.1 Offline Suite (tests/*.py)"]
    end

    ST --> LG
    LG --> AG
    AG --> PD
    AG --> LC
    LC --> OL
    LC --> GQ
    LC --> GM
    AG --> TV
    ENV --> ST
    PT -.->|"73 Automated Tests"| AG
```

### Key Packages & Versions

| Layer | Package | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | `streamlit` | `1.68.0` | Interactive form, live `%` circular loader, progress bar, tabbed report |
| **Workflow Engine** | `langgraph` | `1.2.15` | Parallel agent fan-out, join barrier, live event streaming |
| **LLM Abstraction** | `langchain-core` | `1.8.5` | System/Human message isolation and structured schema binding |
| **Local LLM** | `langchain-ollama` | `1.1.0` | Local inference client (`ChatOllama`) with process lock |
| **Groq Cloud LLM** | `langchain-groq` | `1.1.3` | High-speed cloud inference client (`ChatGroq`) |
| **Gemini Cloud LLM** | `langchain-google-genai` | `4.5.4` | Google Gemini structured JSON output client |
| **Validation** | `pydantic` | `2.14.1` | Strict input normalization, URL checks, citation & currency grounding |
| **Search HTTP Client** | `httpx` | `0.28.1` | Bounded Tavily API calls and local Ollama `/api/tags` probe |
| **Configuration** | `python-dotenv` | `1.2.4` | Local `.env` loading with env/secrets precedence |
| **Testing** | `pytest` | `9.1.1` | 73 offline tests covering agents, schemas, services, workflow, and UI |

---

## 4. Project Structure

```text
CompareAI-Agentic/
├── app.py                        # Streamlit entry point, form, session cache, live circular % loader, and progress bar
├── config.py                     # Multi-provider settings loader (env > Streamlit secrets > .env) with secret masking
├── requirements.txt              # Pinned Python dependencies for reproducible installs
├── .env.example                  # Template environment configuration for Ollama, Groq, Gemini, and Tavily
├── .gitignore                    # Excludes secrets (.env, secrets.toml), caches, and virtual environments
├── README.md                     # Project documentation, diagrams, structure, and setup instructions
├── .streamlit/
│   └── config.toml               # Streamlit custom teal/light theme, font, and client settings
├── agents/
│   ├── __init__.py               # Agents package initializer
│   ├── evidence.py               # Untrusted-data prompt rules, bounded Tavily fetch, and verbatim quote verifier
│   ├── research_agent.py         # Extracts brand, model, prices, features, and aligned specifications
│   ├── review_agent.py           # Extracts customer satisfaction, advantages, disadvantages, and recurring problems
│   └── decision_agent.py         # Synthesizes two-sided recommendation, price-to-performance, use cases, and issues
├── schemas/
│   ├── __init__.py               # Schemas package initializer
│   └── output_schema.py          # Pydantic models with strict URL, numeric, and cross-source grounding validators
├── tools/
│   ├── __init__.py               # Tools package initializer
│   ├── errors.py                 # Sanitized user-facing ServiceError exception without leaked secrets
│   └── search_tool.py            # Thread-safe Tavily search, Ollama/Groq/Gemini clients, retries, and health probe
├── ui/
│   ├── __init__.py               # UI package initializer
│   └── report.py                 # Markdown-safe report renderer, Left/Right % scorecards, spec table, and sources
├── workflow/
│   ├── __init__.py               # Workflow package initializer
│   ├── graph.py                  # LangGraph fork-join workflow compilation, streaming, and final output validation
│   └── state.py                  # TypedDict workflow state and timestamped ComparisonRun snapshot
└── tests/
    ├── test_agents.py            # Offline agent extraction, quote verification, currency, and grounding tests
    ├── test_services.py          # Provider client, retry, error sanitization, and lock concurrency tests
    ├── test_ui.py                # Streamlit AppTest form, progress loader, scorecards, cache, and reset tests
    ├── test_validation.py        # Pydantic request sanitization, URL safety, and schema integrity tests
    └── test_workflow.py          # LangGraph parallel execution, join gate, and end-to-end mocked tests
```

---

## 5. Setup & Installation

### Prerequisites
- **Python 3.11 or 3.12**
- **Tavily API Key** (required for web search across all LLM modes)
- **One LLM Backend:**
  - **Local Ollama** (`ollama serve` running locally with e.g. `qwen2.5:7b` or `qwen2.5:3b`), **or**
  - **Groq API Key** (`LLM_PROVIDER=groq`), **or**
  - **Google Gemini API Key** (`LLM_PROVIDER=gemini`)

### Option A: Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

### Option B: Linux / WSL (Ubuntu 24.04)

> Useful on Windows systems where Smart App Control blocks unsigned `.pyd` extensions inside Windows `.venv`.

```bash
sudo apt-get update && sudo apt-get install -y python3.12-venv python3-pip
python3 -m venv ~/.venvs/compareai
~/.venvs/compareai/bin/python -m pip install -r requirements.txt
cp -n .env.example .env
```

### Configure `.env`

Edit `.env` (never commit `.env` to Git) and set `TAVILY_API_KEY` plus your chosen provider:

```dotenv
# Choose one: ollama | groq | gemini
LLM_PROVIDER=groq

# Option 1: Groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

# Option 2: Local Ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b

# Option 3: Google Gemini
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-3.1-flash-lite

# Required for web research
TAVILY_API_KEY=your_tavily_api_key
```

---

## 6. Run & Test

### Run the Streamlit Dashboard

**Windows / Linux:**
```bash
python -m streamlit run app.py
```

**From Windows Host via WSL Ubuntu:**
```powershell
wsl -d Ubuntu-24.04 -- bash -lc "cd /mnt/c/Users/jlaks/Downloads/AI-Projects/CompareAI-Agentic && ~/.venvs/compareai/bin/python -m streamlit run app.py --server.port 8502 --server.address 0.0.0.0"
```

### Run the Automated Test Suite (73 Tests)

```bash
python -m pytest -v
```

---

## 7. Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (keep `.env` excluded via `.gitignore`).
2. In **Streamlit Community Cloud**, select the repository, branch `main`, and entry point `app.py`.
3. Choose **Python 3.11** in Advanced Settings and configure Secrets in TOML format:

   ```toml
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "your_groq_api_key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   TAVILY_API_KEY = "your_tavily_api_key"
   ```

4. Deploy and run a live comparison.

---

## 8. Security, Grounding & Limitations

- **Prompt-Injection Defense:** Retrieved snippets are tagged as untrusted data (`UNTRUSTED_DATA`), URLs are stripped from extraction payloads, and agents have zero command-execution or link-following tools.
- **No Unverified Citations:** Quotes are matched locally against retrieved source text before source URLs are bound, and `ComparisonResult` rejects ungrounded specs or one-sided citations.
- **Known Limitations:** Live outputs depend on Tavily search snippets at query time, regional currency availability, and free-tier rate/token limits on cloud providers (`groq` / `gemini`). Reports are cached in session memory only (15 minutes, max 4 entries).
