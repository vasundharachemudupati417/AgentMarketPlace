# 🤖 Agent Market Place

The **Agent Market Place** is a dual-mode AI operating system designed to run, test, and benchmark Large Language Models (LLMs) side-by-side — both **locally offline** via Ollama and **in the cloud** via Groq.

Whether you want complete data privacy on your own computer or lightning-fast cloud execution (800+ tokens/sec), this tool lets you route queries to multiple models simultaneously, compare their outputs objectively, and track their performance over time on your own personal ELO leaderboard.

---

## ✨ Features

- **Dual-Mode Execution (Local & Cloud):** Seamlessly switch between local offline Ollama models (`gemma:2b`, `llama3:8b`, etc.) and blazing-fast cloud models via Groq (`llama-3.3-70b-versatile`, `mixtral-8x7b-32768`, etc.) with a single click.
- **Real-Time Streaming Benchmarks:** Send the same prompt to multiple models simultaneously. Watch the progress stream in real-time without hanging, and instantly see who wins on speed, quality, and logic.
- **Smart Auto-Pilot Routing:** Not sure which model to use? The router automatically selects the best model using a composite score based on historical accuracy, latency metrics dynamically pulled from your database, and your personal ELO ratings.
- **Personal ELO Leaderboard:** Every time a model wins a benchmark (or you manually vote for it using the integrated thumbs up/down feedback), its ELO rating changes. Over time, you build a statistically accurate leaderboard of the smartest models for your workflows.
- **Context-Aware Interactions & Memory:** Built-in safeguards monitor your conversation length and warn you if the context window is getting too large, ensuring response quality never degrades.
- **Granular Generation Controls:** Tweak `temperature` and `max_tokens` on the fly, directly altering how models behave whether in chat mode or multi-model benchmark mode.
- **Smart RAG Document Intelligence:** Upload a PDF or Text file. The app automatically chunks it and uses semantic embeddings (via `nomic-embed-text`) to extract the exact context the model needs without blowing up the context window.
- **Data Export & Reusability:** One-click CSV and JSON exports for your benchmark results, and a "Rerun Benchmark" capability for iterative testing.
- **Live HTML/SVG Previews:** If a model writes UI code, the app renders it live in a sandboxed iframe immediately.
- **Secure by Default:** All API keys and user configurations are safely stored in `config.json`, which is automatically excluded from Git to prevent accidental key exposure.

---

## 🚀 Getting Started

### 1. Prerequisites
1. **Python 3.10+** (Ensure it is in your system PATH).
2. *(Optional for Local Mode)* **Ollama** installed and running. Download it from [ollama.com](https://ollama.com/).
3. *(Optional for Cloud Mode)* A free API key from [console.groq.com](https://console.groq.com/).

### 2. Install Local Models (If using Ollama)
Before running the app locally, open your terminal and pull a few models into Ollama:
```bash
ollama pull qwen2.5:1.5b
ollama pull llama3.2:1b
ollama pull gemma:2b
ollama pull nomic-embed-text  # Required for high-quality PDF/RAG features
```

### 3. Launch the App
Just run the launch script in your terminal:
```powershell
.\start.bat
```
This script will automatically:
1. Verify Ollama is running (if installed).
2. Install any missing Python dependencies (`requirements.txt`).
3. Boot the FastAPI backend (`server.py`).
4. Launch the Streamlit frontend (`app.py`) in your browser.

---

## 🛠️ Tech Stack
- **Frontend:** Streamlit with custom JS injection for UX focus management
- **Backend:** FastAPI, SQLite (for persistent caching, metrics, and chat history)
- **Engine:** Ollama (Local LLM client) & Groq API (Cloud LLM client)
- **Vector DB:** Custom persistent SQLite-backed cosine similarity store

---

## 📁 Architecture
- `app.py`: The main Streamlit user interface, handling chat, comparison, cloud configuration, and dynamic UI state.
- `server.py`: The FastAPI backend handling history, caching, and model connection endpoints.
- `marketplace.py`: The robust evaluation engine that scores models objectively on latency, quality heuristics, and logic.
- `router.py`: The intelligence that auto-selects models based on real database metrics and prompt intention.
- `registry.py`: Agent profile manager parsing real metrics from your runtime history.
- `rag.py`: Handles chunking and semantic embeddings for document uploads.

---
*Built for the AI tinkerer who wants to own their intelligence.*
