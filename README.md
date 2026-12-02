# flytbase-drone-security-agent

**Drone Security Analyst Agent** for the **FlytBase AI Engineer Assignment**.

An autonomous security-patrol analyst that ingests drone telemetry and visual observations, indexes every frame in SQLite with TF-IDF semantic search, tracks entities and zone streaks across frames, raises prioritized `CRITICAL` / `WARNING` / `INFO` alerts with guard and dock recommendations, and answers operator questions through a tool-calling LangChain agent. A 4-tab Streamlit Ground Control Station (GCS) puts it all in front of the operator.

---

## 1. Project Overview

A patrolling drone produces a continuous stream of frames, each carrying GPS position, altitude, battery level, a property zone, and a visual description. A human operator cannot realistically watch that stream, and frame-by-frame checks miss anything that only makes sense over time. This project turns the raw stream into actionable security intelligence:

- **Streaming input:** drone telemetry (`lat`, `lon`, `altitude`, `battery`, `zone`) plus visual observations for each frame.
- **Searchable index:** every frame is stored in SQLite and also vectorized with TF-IDF, so both exact queries (object, time range, zone) and fuzzy semantic queries work.
- **Cross-frame context:** entities are normalized, counted across timestamps, and tracked as consecutive-frame streaks per zone.
- **Prioritized alerts:** `CRITICAL`, `WARNING`, and `INFO` alerts, each with an actionable guard or dock recommendation.
- **Conversational analyst:** a 1-sentence executive patrol summary and interactive follow-up Q&A through a LangChain agent.
- **Ground Control Station:** a 4-tab Streamlit UI for operators.

### Bundled scenario: `data/sample_stream.json`

The simulated patrol contains **20 chronological frames**, including:

| Event | Details |
|---|---|
| Repeat vehicle | Blue Ford F150 sighted at **08:15**, **12:00**, and **16:40** |
| After-hours loitering | Person loitering at the **Main Gate** from **00:01 to 00:03** |
| Low drone battery | **18%** battery at **21:15** |

---

## 2. Key Features & Innovations

| Component | Capability |
|---|---|
| **`VLMProcessor`** (`src/vlm_processor.py`) | Three interchangeable perception modes: `simulated`, `api_vlm`, and a lazy-loaded HuggingFace `local_blip_clip` mode using `Salesforce/blip-image-captioning-base` and `openai/clip-vit-base-patch32`. Every mode returns the same `FrameObservation`. |
| **`FrameIndexer`** (`src/frame_indexer.py`) | SQLite store at `data/drone_index.db` with indexed `timestamp` and `zone` columns, combined with TF-IDF cosine-similarity search. Exposes `query_by_object`, `query_by_time_range`, `query_by_zone`, and `semantic_search`. |
| **`ContextManager`** (`src/context_manager.py`) | Normalizes entities (`Blue Ford F150`, `White Delivery Van`, `Person`), tracks occurrence counts across timestamps, and tracks consecutive zone streaks. |
| **`AlertEngine`** (`src/alert_engine.py`) | Hybrid rule engine producing `CRITICAL` (`AFTER_HOURS_LOITERING`), `WARNING` (`LOW_DRONE_BATTERY`), and `INFO` (`REPEAT_VEHICLE_ENTRY`) alerts, each with an actionable guard or dock recommendation. |
| **`DroneSecurityAgent`** (`src/agent.py`) | LangChain agent running `openai/gpt-oss-20b` via `langchain-groq`, with 4 tools (`search_frames_by_object`, `search_frames_by_time`, `semantic_search_frames`, `get_security_alerts_and_counts`), `generate_patrol_summary()` for a 1-sentence executive summary, `answer_followup()` for interactive Q&A, and a deterministic rule-based fallback when the LLM is unavailable. |
| **Streamlit GCS** (`app.py`, `.streamlit/config.toml`) | 4-tab UI: **Tactical Ops** (SVG property radar, 24-hour threat risk timeline, autonomous dock dispatch, JSON incident dossier export), **Frame-by-Frame Indexer**, **Summary & Analyst Q&A**, and **VLM Single-Frame Lab**. |

### Policy configuration (`config.py`)

| Setting | Value |
|---|---|
| Geofenced property zones (6) | `Main Gate`, `Garage`, `Perimeter North`, `Perimeter South`, `Warehouse`, `Docking Station` |
| Quiet hours | `23:00–05:00` |
| Loitering threshold | `3` frames |
| Repeat vehicle threshold | `2` sightings |
| Low battery threshold | `20%` |
| LLM | Groq, `openai/gpt-oss-20b` |

---

## 3. Repository Structure

```text
flytbase-drone-security-agent/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── sample_stream.json
│   └── drone_index.db
├── docs/
│   ├── architecture.jpg
│   └── flowchart.jpg
├── src/
│   ├── __init__.py
│   ├── vlm_processor.py
│   ├── frame_indexer.py
│   ├── context_manager.py
│   ├── alert_engine.py
│   └── agent.py
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py
│   └── benchmark_scale.py
├── app.py
├── config.py
├── README.md
├── requirements.txt
├── test_step1.py
├── test_step2.py
└── test_step3.py
```

| Path | Purpose |
|---|---|
| `app.py` | Streamlit Ground Control Station (4 tabs) |
| `config.py` | Zones, quiet hours, thresholds, LLM settings |
| `.streamlit/config.toml` | Streamlit configuration |
| `data/sample_stream.json` | 20 simulated chronological frames |
| `data/drone_index.db` | SQLite frame index |
| `docs/architecture.jpg`, `docs/flowchart.jpg` | Architecture and flow diagrams used in this README |
| `src/vlm_processor.py` | `VLMProcessor` returning `FrameObservation` |
| `src/frame_indexer.py` | `FrameIndexer` (SQLite + TF-IDF) |
| `src/context_manager.py` | `ContextManager` (entities, counts, streaks) |
| `src/alert_engine.py` | `AlertEngine` (alerts and recommendations) |
| `src/agent.py` | `DroneSecurityAgent` (LangChain, tools, summary, Q&A) |
| `tests/test_pipeline.py` | 9 `pytest` cases |
| `tests/benchmark_scale.py` | 1,000-frame scale benchmark |
| `test_step1.py`, `test_step2.py`, `test_step3.py` | Step-by-step development test scripts |
| `requirements.txt` | Python dependencies |

---

## 4. Setup & Execution

### Prerequisites

- Python **3.10+**
- *(Optional)* a `GROQ_API_KEY` for the LLM-backed agent. Without it, the agent uses its deterministic rule-based fallback.

### Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
cd flytbase-drone-security-agent
python -m venv venv
venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
cd flytbase-drone-security-agent
python -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### (Optional) Set the Groq API key

**Windows (PowerShell)**

```powershell
$env:GROQ_API_KEY = "your-groq-api-key"
```

**macOS / Linux**

```bash
export GROQ_API_KEY="your-groq-api-key"
```

### Launch the Ground Control Station

```bash
streamlit run app.py
```

### Run the test suite

```bash
pytest -v
```

### Run the scale benchmark

```bash
python -m tests.benchmark_scale
```

---

## 5. Architecture & Design Rationale

### System architecture

![System Architecture](docs/architecture.jpg)

### Data-flow chart

![Data Flow Chart](docs/flowchart.jpg)

### Design rationale

**Swappable perception.** `VLMProcessor` hides three very different backends (a simulator, a hosted vision API, and a local BLIP + CLIP pipeline) behind one `FrameObservation` type. Downstream components never need to know which backend produced a frame, so the system can be developed offline and later pointed at real vision models without code changes. The HuggingFace models are lazy-loaded, so the app starts quickly and only pulls the heavy weights when `local_blip_clip` is selected.

**Hybrid SQLite + TF-IDF retrieval.** Structured questions such as "what happened in the Garage between 12:00 and 13:00?" are best served by indexed SQL on `timestamp` and `zone`. Fuzzy questions such as "anything that looks like a delivery?" need semantic matching. `FrameIndexer` offers both (`query_by_object`, `query_by_time_range`, `query_by_zone`, `semantic_search`). TF-IDF cosine similarity keeps the semantic path lightweight, fast, and fully deterministic.

**Context-aware alerting, not single-frame checks.** A person at the Main Gate at 00:01 is not conclusive on its own; a person present for 3 consecutive frames during quiet hours is. `ContextManager` owns entity normalization, occurrence counts, and zone streaks, and `AlertEngine` consumes that state. This separates "what has been happening" from "what should be raised," keeps rules easy to test, and keeps every threshold centralized in `config.py`.

**Tool-calling LLM reasoning with deterministic fallback.** `DroneSecurityAgent` exposes exactly four tools and lets `openai/gpt-oss-20b` choose among them, so answers are grounded in indexed evidence rather than free-form recall. Alert generation itself never depends on the LLM, and the agent falls back to deterministic rules when the LLM is unavailable. The system therefore always produces a correct answer path, and critical alert recall is independent of model behavior.

**Operator-first 4-tab UI.** The Streamlit GCS is organized around operator tasks: situational awareness (Tactical Ops with SVG property radar, 24-hour threat risk timeline, autonomous dock dispatch, and JSON incident dossier export), evidence review (Frame-by-Frame Indexer), briefing and questions (Summary & Analyst Q&A), and perception debugging (VLM Single-Frame Lab).

### Verified Metrics

Measured with `pytest -v` and `python -m tests.benchmark_scale` on a 1,000-frame stream:

| Metric | Result |
|---|---|
| Test suite | **9/9** `pytest` cases passing |
| End-to-end throughput | **2,500.1 frames/sec** (**0.400 s** total for 1,000 frames) |
| Batch SQLite indexing | **0.032 ms/frame** |
| Object query latency | **5.71 ms** |
| Critical alert recall | **3/3 (100.0%)** |
| Peak RAM | **2.53 MB** |

---

## 6. AI-Tools Impact Log

AI assistants accelerated scaffolding and iteration. Every generated artifact was reviewed, run, and verified manually before being accepted.

| Tool | How it was used | Manual verification and engineering ownership |
|---|---|---|
| **Gemini** | Initial project scaffolding and early iteration on the module layout, simulated frame stream, and first drafts of the pipeline components. | Reviewed generated code, aligned module boundaries with the assignment requirements, and ran each stage end to end. |
| **Claude** | Iteration on the indexer, context tracking, alert logic, agent tool design, Streamlit UI, documentation, and architecture diagrams. | Validated behavior against the 9-case `pytest` suite, confirmed alert thresholds and critical-alert recall on the sample stream, and reproduced benchmark numbers with `python -m tests.benchmark_scale`. |

**Engineering ownership.** Architecture decisions (hybrid SQLite + TF-IDF retrieval, context-aware alerting, deterministic fallback), threshold choices in `config.py`, test design, and all reported metrics were verified manually. Reported performance figures come from the benchmark script, not from model-generated estimates.

---

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| **No `GROQ_API_KEY` set** | The agent automatically uses its deterministic rule-based fallback. Alerts, search, summaries, and Q&A still work; set `GROQ_API_KEY` to enable the `openai/gpt-oss-20b` LLM path via `langchain-groq`. |
| **`local_blip_clip` is slow on first run** | The `Salesforce/blip-image-captioning-base` and `openai/clip-vit-base-patch32` weights are downloaded and loaded lazily on first use. Later runs reuse the cached models. |
| **Stale or inconsistent index** | Delete `data/drone_index.db` and rerun the app or tests; the index is regenerated from `data/sample_stream.json`. |
