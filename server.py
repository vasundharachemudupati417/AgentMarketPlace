"""
server.py - FastAPI Backend Server for Agent Marketplace
Handles chat streaming, model routing, benchmark evaluation, and persistent storage.
Updated with memory tag cleanup and context window support.
"""
# Hot reload triggered: 2024-05-22

import json
import sqlite3
class AutoCloseDB:
    def __init__(self, *args, **kwargs):
        import sqlite3
        if not args and not kwargs:
            args = ("benchmark.db",)
            kwargs = {"check_same_thread": False}
        self.conn = sqlite3.connect(*args, **kwargs)
    def __getattr__(self, name):
        return getattr(self.conn, name)
    def __setattr__(self, name, value):
        if name == "conn":
            super().__setattr__(name, value)
        else:
            setattr(self.conn, name, value)
    def __enter__(self):
        return self.conn.__enter__()
    def __exit__(self, *args):
        return self.conn.__exit__(*args)
    def __del__(self):
        try: self.conn.close()
        except: pass

import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from marketplace import AgentMarketplace
from marketplace import DEFAULT_WEIGHTS, TASK_PRESETS
from registry import AgentRegistry, seed_registry

_registry = AgentRegistry()
seed_registry(_registry)


DB_PATH = Path(__file__).with_name("marketplace.db")


def init_db():
    """Initialize SQLite database."""
    conn = AutoCloseDB()
    cursor = conn.cursor()
    
    cursor.execute("PRAGMA journal_mode=WAL;")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS queries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query_text TEXT NOT NULL,
        best_model TEXT NOT NULL,
        best_response TEXT NOT NULL,
        best_score REAL NOT NULL,
        all_results TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        latency_ms REAL NOT NULL,
        task_mode TEXT DEFAULT 'Balanced'
    )
    """)

    try:
        cursor.execute("ALTER TABLE queries ADD COLUMN task_mode TEXT DEFAULT 'Balanced'")
    except sqlite3.OperationalError:
        pass  # Column already exists

    try:
        cursor.execute("ALTER TABLE queries ADD COLUMN user_rating INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # Column already exists

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS elo_ratings (
        model TEXT PRIMARY KEY,
        elo REAL DEFAULT 1200.0
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        metadata TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (session_id) REFERENCES chat_sessions(id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS prompt_templates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT UNIQUE NOT NULL,
        content TEXT NOT NULL
    )
    """)
    
    # Seed default templates if empty
    cursor.execute("SELECT COUNT(*) FROM prompt_templates")
    if cursor.fetchone()[0] == 0:
        defaults = [
            ("Creative Writing", "Write a creative and engaging story about {query}."),
            ("Code Review", "Review the following code for bugs, security issues, and best practices:\n\n{query}"),
            ("Explain Like I'm 5", "Explain the following concept simply, as if I were a 5-year-old:\n\n{query}"),
            ("Translate to French", "Translate the following text into fluent, natural-sounding French:\n\n{query}")
        ]
        cursor.executemany("INSERT INTO prompt_templates (title, content) VALUES (?, ?)", defaults)

    conn.commit()
    conn.close()


init_db()

app = FastAPI(title="AI Agent Marketplace Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import threading
import contextlib

_warmup_complete = False

@app.on_event("startup")
def warmup_models():
    def _warmup():
        global _warmup_complete
        try:
            import ollama
            client = ollama.Client(host="http://127.0.0.1:11434")
            client.list()  # Just verify connection
        except Exception:
            pass
        finally:
            _warmup_complete = True

    threading.Thread(target=_warmup, daemon=True).start()



class QueryRequest(BaseModel):
    query_text: str = Field(..., min_length=1)
    models: list[str] | None = None
    task_mode: str = "Balanced"
    weights: dict[str, float] | None = None
    per_model_timeout: int = Field(240, ge=30, le=600)
    messages: list | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    custom_system_prompt: str | None = None
    use_web_search: bool = False
    images: list[str] | None = None
    model_params: dict[str, dict] | None = None
    use_cloud: bool = False
    cloud_provider: str | None = None
    cloud_base_url: str | None = None
    cloud_api_key: str | None = None

class RouteRequest(BaseModel):
    query_text: str
    task_mode: str = "Balanced"

@app.post("/route")
def route_model(request: RouteRequest):
    from router import AgentRouter
    router = AgentRouter(_registry)
    best = router.route_query(request.query_text, request.task_mode)
    return {"best_model": best.model_name if best else list(AgentMarketplace().MODELS.keys())[0]}


class QueryResponse(BaseModel):
    query_id: int
    best_model: str
    best_response: str
    best_score: float
    all_results: list
    latency_ms: float
    timestamp: str


class OverrideRequest(BaseModel):
    best_model: str


def ollama_model_name(model):
    if isinstance(model, dict):
        return model.get("name") or model.get("model")
    return getattr(model, "name", None) or getattr(model, "model", None)


def fetch_web_context(query: str, max_results: int = 4) -> str:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            if not results:
                return ""
            context_blocks = []
            for i, r in enumerate(results, 1):
                title = r.get("title", "Untitled")
                url = r.get("href", "#")
                body = r.get("body", "")
                context_blocks.append(f"[{i}] [{title}]({url})\nExcerpt: {body}")
            return "\n\n".join(context_blocks)
    except Exception as e:
        print(f"Web search error: {e}")
        return ""



def model_name_matches(configured_model, installed_models):
    if configured_model in installed_models:
        return True
    if ":" not in configured_model and f"{configured_model}:latest" in installed_models:
        return True
    return False


def row_to_history_item(row, include_results=False):
    item = {
        "id": row["id"],
        "query_text": row["query_text"],
        "best_model": row["best_model"],
        "best_response": row["best_response"],
        "best_score": row["best_score"],
        "latency_ms": row["latency_ms"],
        "timestamp": row["timestamp"],
    }
    if "task_mode" in row.keys():
        item["task_mode"] = row["task_mode"]
    if "user_rating" in row.keys():
        item["user_rating"] = row["user_rating"]
    if include_results:
        try:
            item["all_results"] = json.loads(row["all_results"])
        except json.JSONDecodeError:
            item["all_results"] = []
    return item


@app.get("/health")
def health_check():
    """Check if the API and configured backend (Ollama or Cloud) is reachable."""
    try:
        from config import load_config
        config = load_config()
        use_cloud = config.get("use_cloud", False)
        
        benchmark_models = list(AgentMarketplace().MODELS.keys())
        
        if use_cloud:
            cloud_api_key = config.get("cloud_api_key")
            cloud_base_url = config.get("cloud_base_url")
            
            if not cloud_api_key:
                raise ValueError("Cloud Mode is enabled but API Key is missing.")
                
            from openai import OpenAI
            client = OpenAI(base_url=cloud_base_url, api_key=cloud_api_key)
            models = client.models.list()
            installed_models = {m.id for m in models.data}
            
            # For cloud, we assume all configured benchmark models are available since we aren't enforcing local downloads
            available_benchmark_models = benchmark_models
            missing_benchmark_models = []
            
            return {
                "status": "healthy",
                "ollama_connected": True,  # Keep this key true so frontend proceeds
                "warmup_complete": _warmup_complete,
                "ollama_models_installed": len(installed_models),
                "benchmark_models_configured": len(benchmark_models),
                "benchmark_models_available": len(available_benchmark_models),
                "benchmark_models": benchmark_models,
                "available_benchmark_models": available_benchmark_models,
                "missing_benchmark_models": missing_benchmark_models,
            }
        else:
            import ollama
            client = ollama.Client(host="http://127.0.0.1:11434")
            models = client.list()
            model_list = getattr(models, "models", None)
            if model_list is None and isinstance(models, dict):
                model_list = models.get("models", [])

            installed_models = {
                name for name in (ollama_model_name(model) for model in model_list or [])
                if name
            }
            available_benchmark_models = [
                model for model in benchmark_models
                if model_name_matches(model, installed_models)
            ]
            missing_benchmark_models = [
                model for model in benchmark_models
                if not model_name_matches(model, installed_models)
            ]

            return {
                "status": "healthy",
                "ollama_connected": True,
                "warmup_complete": _warmup_complete,
                "ollama_models_installed": len(installed_models),
                "benchmark_models_configured": len(benchmark_models),
                "benchmark_models_available": len(available_benchmark_models),
                "benchmark_models": benchmark_models,
                "available_benchmark_models": available_benchmark_models,
                "missing_benchmark_models": missing_benchmark_models,
            }
    except Exception as e:
        return {
            "status": "degraded",
            "ollama_connected": False,
            "warmup_complete": _warmup_complete,
            "benchmark_models_configured": len(AgentMarketplace().MODELS),
            "benchmark_models": list(AgentMarketplace().MODELS.keys()),
            "error": str(e),
        }


@app.get("/models")
def get_models():
    """Return configured benchmark models and their quality priors."""
    return {
        "task_modes": list(TASK_PRESETS.keys()),
        "default_weights": DEFAULT_WEIGHTS,
        "models": [
            {"name": model, "quality": quality}
            for model, quality in AgentMarketplace().MODELS.items()
        ]
    }

from config import load_config, save_config

class ConfigUpdate(BaseModel):
    temperature: float | None = None
    max_tokens: int | None = None
    custom_system_prompt: str | None = None
    per_model_timeout: int | None = None
    use_cloud: bool | None = None
    cloud_provider: str | None = None
    cloud_base_url: str | None = None
    cloud_api_key: str | None = None

@app.get("/config")
def get_config():
    """Returns the persistent UI configuration."""
    return load_config()

@app.post("/config")
def update_config(config: ConfigUpdate):
    """Updates the persistent UI configuration (only provided fields are changed)."""
    current = load_config()
    update_data = {k: v for k, v in config.model_dump().items() if v is not None}
    current.update(update_data)
    if save_config(current):
        return {"status": "success", "config": current}
    raise HTTPException(status_code=500, detail="Failed to save config")


from fastapi.responses import StreamingResponse

@app.post("/query")
def submit_query(request: QueryRequest):
    """Submit a query and stream progress, returning the best model response."""
    query_text = request.query_text.strip()
    if not query_text:
        raise HTTPException(status_code=422, detail="Query text cannot be empty")
    if request.models is not None and not request.models:
        raise HTTPException(status_code=422, detail="Select at least one model")

    # Auto-Pilot Routing
    models_to_run = request.models
    if models_to_run and len(models_to_run) == 1 and models_to_run[0] == "auto":
        from router import AgentRouter
        router = AgentRouter(_registry)
        best_agent = router.route_query(query_text, request.task_mode)
        if best_agent:
            models_to_run = [best_agent.model_name]
        else:
            models_to_run = list(AgentMarketplace().MODELS.keys())[:1] # Fallback

    def event_stream():
        try:
            mp = AgentMarketplace()
            start = time.time()
            
            custom_sys = request.custom_system_prompt
            if request.use_web_search:
                web_context = fetch_web_context(query_text)
                if web_context:
                    if not custom_sys:
                        from agents import prompt_for_mode
                        custom_sys = prompt_for_mode(request.task_mode)
                    custom_sys += f"\n\n[LIVE INTERNET CONTEXT - Use this to answer accurately if relevant]:\n{web_context}"

            # Start the generator
            generator = mp.submit_query(
                query_text,
                model_names=models_to_run,
                task_mode=request.task_mode,
                weights=request.weights,
                per_model_timeout=request.per_model_timeout,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                custom_system_prompt=custom_sys,
                images=request.images,
                model_params=request.model_params,
                use_cloud=request.use_cloud,
                cloud_provider=request.cloud_provider,
                cloud_base_url=request.cloud_base_url,
                cloud_api_key=request.cloud_api_key,
            )
            
            result = None
            for event in generator:
                if event.get("status") == "complete":
                    result = event["result"]
                    break
                else:
                    yield json.dumps(event) + "\n"

            if not result:
                raise RuntimeError("Benchmark completed without returning a result.")
                
            latency = (time.time() - start) * 1000

            best = result["best"]
            all_results = result["all_results"]
            scoring_weights = result.get("scoring_weights", {})

            # Build human-readable winner reason
            if len(all_results) > 1:
                sorted_results = sorted(all_results, key=lambda r: r.get("score", 0), reverse=True)
                winner = sorted_results[0]
                runner_up = sorted_results[1]
                latency_diff = round(runner_up["latency"] - winner["latency"], 0)
                quality_diff = round(winner.get("quality", 0) - runner_up.get("quality", 0), 2)
                reasons = []
                if quality_diff > 0.05:
                    reasons.append(f"higher quality (+{quality_diff:.2f})")  
                if latency_diff > 100:
                    reasons.append(f"faster (+{int(latency_diff)}ms)")
                winner_reason = f"Won on {' and '.join(reasons)}" if reasons else "Scored highest overall"
            else:
                winner_reason = "Only model evaluated"
                scoring_weights = {}

            # Attach score breakdown per result
            for r in all_results:
                r["score_breakdown"] = {
                    "quality": round(r.get("quality", 0), 3),
                    "score": round(r.get("score", 0), 4),
                }
                r["scoring_weights"] = scoring_weights
                r["winner_reason"] = winner_reason if r["model"] == best["model"] else ""

            conn = AutoCloseDB()
            cursor = conn.cursor()

            cursor.execute("""
            INSERT INTO queries
            (query_text, best_model, best_response, best_score, all_results, latency_ms, task_mode)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                query_text,
                best["model"],
                best["response"],
                best["score"],
                json.dumps([
                    {
                        "model": r["model"],
                        "score": r["score"],
                        "latency": r["latency"],
                        "tokens": r["tokens"],
                        "prompt_tokens": r["prompt_tokens"],
                        "token_source": r["token_source"],
                        "success": r["success"],
                        "response": r["response"],
                        "error": r["error"],
                        "quality": r.get("quality", 0.0),
                    }
                    for r in all_results
                ]),
                latency,
                request.task_mode,
            ))

            # ELO Update Logic
            if len(all_results) > 1:
                for r in all_results:
                    cursor.execute("INSERT OR IGNORE INTO elo_ratings (model, elo) VALUES (?, 1200.0)", (r["model"],))
                conn.commit()

                cursor.execute("SELECT model, elo FROM elo_ratings")
                elo_dict = {row[0]: row[1] for row in cursor.fetchall()}
                
                # Pre-calculate ELO updates to avoid stacking math in a single session
                # Dynamic K-factor to prevent volatile ratings when running many models at once
                K = max(4.0, 32.0 / max(1.0, len(all_results) - 1))
                updates = {}

                for i in range(len(all_results)):
                    for j in range(i + 1, len(all_results)):
                        model_a = all_results[i]["model"]
                        model_b = all_results[j]["model"]
                        elo_a = elo_dict.get(model_a, 1200.0)
                        elo_b = elo_dict.get(model_b, 1200.0)

                        score_a = all_results[i].get("score", 0)
                        score_b = all_results[j].get("score", 0)

                        # Ignore timeouts (0 score) in ELO calculation
                        if score_a == 0 or score_b == 0:
                            continue

                        expected_a = 1 / (1 + 10 ** ((elo_b - elo_a) / 400))
                        expected_b = 1 / (1 + 10 ** ((elo_a - elo_b) / 400))

                        if score_a > score_b:
                            s_a, s_b = 1.0, 0.0
                        elif score_a < score_b:
                            s_a, s_b = 0.0, 1.0
                        else:
                            s_a, s_b = 0.5, 0.5

                        updates[model_a] = updates.get(model_a, 0.0) + K * (s_a - expected_a)
                        updates[model_b] = updates.get(model_b, 0.0) + K * (s_b - expected_b)

                for m, delta in updates.items():
                    if delta != 0:
                        cursor.execute("UPDATE elo_ratings SET elo = elo + ? WHERE model = ?", (delta, m))

            conn.commit()
            query_id = cursor.lastrowid
            conn.close()

            final_payload = {
                "query_id": query_id,
                "best_model": best["model"],
                "best_response": best["response"],
                "best_score": round(best["score"], 4),
                "all_results": all_results,
                "latency_ms": round(latency, 2),
                "timestamp": datetime.now().isoformat(),
            }
            
            yield json.dumps({"status": "complete", "result": final_payload}) + "\n"

        except Exception as e:
            yield json.dumps({"status": "error", "detail": str(e)}) + "\n"

    def safe_event_stream():
        try:
            for chunk in event_stream():
                yield chunk
        except Exception as e:
            yield json.dumps({"status": "error", "detail": str(e)}) + "\n"

    return StreamingResponse(safe_event_stream(), media_type="application/x-ndjson")


from fastapi import BackgroundTasks

@app.post("/stream")
def stream_query(request: QueryRequest, background_tasks: BackgroundTasks):
    """Stream a single model's response directly with correct message history."""
    query_text = request.query_text.strip()
    if not query_text or not request.models:
        raise HTTPException(status_code=422, detail="Invalid request")

    model = request.models[0]
    if model == "auto":
        from router import AgentRouter
        router = AgentRouter(_registry)
        best_agent = router.route_query(query_text, request.task_mode)
        model = best_agent.model_name if best_agent else list(AgentMarketplace().MODELS.keys())[0]

    from agents import prompt_for_mode

    # Build the messages list with history for multi-turn conversation
    sys_prompt = request.custom_system_prompt if request.custom_system_prompt else prompt_for_mode(request.task_mode)
    if request.use_web_search:
        web_context = fetch_web_context(query_text)
        if web_context:
            sys_prompt += f"\n\n[LIVE INTERNET CONTEXT - Use this to answer accurately if relevant]:\n{web_context}"

    messages = [{"role": "system", "content": sys_prompt}]
    if request.messages:
        # Strip any system messages the client may have sent to avoid duplicates
        for m in request.messages:
            if m.get("role") != "system":
                messages.append({"role": m["role"], "content": m["content"]})
    else:
        messages.append({"role": "user", "content": query_text})

    def save_to_db(query, m_name, response_text, start_time):
        latency = (time.time() - start_time) * 1000
        try:
            conn = AutoCloseDB()
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO queries
            (query_text, best_model, best_response, best_score, all_results, latency_ms, task_mode)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (query, m_name, response_text, 1.0, "[]", latency, request.task_mode))
            conn.commit()
            conn.close()
        except Exception:
            pass

    import cache
    payload_dict = request.model_dump()
    payload_dict["model"] = model
    payload_dict["history_messages"] = messages
    
    cached_chunks = cache.get_cached_response(payload_dict)

    def generate():
        start_t = time.time()
        final_answer = ""
        
        if cached_chunks:
            for chunk in cached_chunks:
                final_answer += chunk
                yield chunk
                time.sleep(0.01) # Simulate stream
            background_tasks.add_task(save_to_db, query_text, model, final_answer, start_t)
            return
            
        try:
            import ollama
            client = ollama.Client(host="http://127.0.0.1:11434", timeout=request.per_model_timeout)
            options = {"temperature": 0.2 if request.task_mode == "Coding" else 0.7}
            if request.temperature is not None:
                options["temperature"] = request.temperature
            if request.max_tokens is not None:
                options["num_predict"] = request.max_tokens

            stream = client.chat(
                model=model,
                messages=messages,
                options=options,
                stream=True
            )
            
            chunk_list = []
            for chunk in stream:
                content = chunk.get("message", {}).get("content", "")
                if content:
                    final_answer += content
                    chunk_list.append(content)
                    yield content
                    
            cache.set_cached_response(payload_dict, chunk_list)
            background_tasks.add_task(save_to_db, query_text, model, final_answer, start_t)
        except Exception as e:
            yield f"[Error: {str(e)}]"

    from fastapi.responses import StreamingResponse
    return StreamingResponse(generate(), media_type="text/plain")


@app.get("/agents")
def list_agents():
    """List available agents from the registry."""
    try:
        agents = _registry.list_all()
        return [
            {
                "id": a.agent_id,
                "name": a.name,
                "description": a.description,
                "model_name": a.model_name,
                "framework": a.framework.value,
                "capabilities": {
                    "tasks": [t.value for t in a.capabilities.supported_tasks],
                    "max_tokens": a.capabilities.max_tokens,
                },
                "metrics": {
                    "accuracy": a.metrics.accuracy_score,
                    "latency_ms": a.metrics.avg_latency_ms,
                    "cost_per_1k": a.metrics.cost_per_1k_tokens,
                }
            }
            for a in agents
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history")
def get_query_history(limit: int = 10, search: str = ""):
    """Get recent queries from the database."""
    try:
        limit = max(1, min(limit, 100))
        conn = AutoCloseDB()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        if search.strip():
            cursor.execute("""
            SELECT *
            FROM queries
            WHERE query_text LIKE ? OR best_response LIKE ? OR best_model LIKE ?
            ORDER BY timestamp DESC
            LIMIT ?
            """, (f"%{search}%", f"%{search}%", f"%{search}%", limit))
        else:
            cursor.execute("""
            SELECT *
            FROM queries
            ORDER BY timestamp DESC
            LIMIT ?
            """, (limit,))

        rows = cursor.fetchall()
        conn.close()

        return [row_to_history_item(row) for row in rows]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{query_id}")
def get_history_detail(query_id: int):
    """Get a complete saved query result."""
    try:
        conn = AutoCloseDB()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM queries WHERE id = ?", (query_id,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="History item not found")

        return row_to_history_item(row, include_results=True)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/export/dpo")
def export_dpo_dataset():
    """Export benchmark history as a JSONL dataset for DPO fine-tuning."""
    try:
        conn = AutoCloseDB()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM queries ORDER BY timestamp DESC")
        rows = cursor.fetchall()
        conn.close()

        def generate_jsonl():
            for row in rows:
                if not row["all_results"]:
                    continue
                try:
                    all_res = json.loads(row["all_results"])
                except Exception:
                    continue
                
                # We need at least 2 models to have a chosen/rejected pair
                if len(all_res) < 2:
                    continue
                    
                # Sort by score to get best and worst
                valid_res = [r for r in all_res if r.get("success", False)]
                if len(valid_res) < 2:
                    continue
                    
                sorted_res = sorted(valid_res, key=lambda x: x.get("score", 0), reverse=True)
                chosen = sorted_res[0].get("response", "").strip()
                rejected = sorted_res[-1].get("response", "").strip()
                
                if chosen and rejected and chosen != rejected:
                    dpo_item = {
                        "prompt": row["query_text"],
                        "chosen": chosen,
                        "rejected": rejected
                    }
                    yield json.dumps(dpo_item) + "\n"
                    
        from fastapi.responses import StreamingResponse
        return StreamingResponse(
            generate_jsonl(), 
            media_type="application/jsonl", 
            headers={"Content-Disposition": "attachment; filename=agent_dpo_dataset.jsonl"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/export/sharegpt")
def export_sharegpt_dataset():
    """Export history in ShareGPT conversation format."""
    try:
        conn = AutoCloseDB()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM queries WHERE best_response IS NOT NULL AND best_response != '' ORDER BY timestamp DESC")
        rows = cursor.fetchall()
        conn.close()

        def generate_jsonl():
            for row in rows:
                item = {
                    "conversations": [
                        {"from": "human", "value": row["query_text"]},
                        {"from": "gpt", "value": row["best_response"]}
                    ]
                }
                yield json.dumps(item) + "\n"

        from fastapi.responses import StreamingResponse
        return StreamingResponse(
            generate_jsonl(), 
            media_type="application/jsonl", 
            headers={"Content-Disposition": "attachment; filename=agent_sharegpt_dataset.jsonl"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/export/alpaca")
def export_alpaca_dataset():
    """Export history in Alpaca instruction format."""
    try:
        conn = AutoCloseDB()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM queries WHERE best_response IS NOT NULL AND best_response != '' ORDER BY timestamp DESC")
        rows = cursor.fetchall()
        conn.close()

        data = [
            {
                "instruction": row["query_text"],
                "input": "",
                "output": row["best_response"]
            }
            for row in rows
        ]

        from fastapi.responses import Response
        return Response(
            content=json.dumps(data, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=agent_alpaca_dataset.json"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/export/csv")
def export_csv_dataset():
    """Export full benchmark database as a CSV report."""
    try:
        import io, csv
        conn = AutoCloseDB()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, timestamp, query_text, best_model, best_score, latency_ms, task_mode FROM queries ORDER BY timestamp DESC")
        rows = cursor.fetchall()
        conn.close()

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID", "Timestamp", "Prompt", "Winning Model", "Score", "Latency (ms)", "Task Mode"])
        for r in rows:
            writer.writerow([r["id"], r["timestamp"], r["query_text"], r["best_model"], r["best_score"], r["latency_ms"], r["task_mode"]])

        from fastapi.responses import Response
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=agent_benchmark_history.csv"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.patch("/history/{query_id}/winner")
def override_winner(query_id: int, request: OverrideRequest):
    """Override the saved winning model for a history item."""
    try:
        conn = AutoCloseDB()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT all_results FROM queries WHERE id = ?", (query_id,))
        row = cursor.fetchone()
        if not row:
            conn.close()
            raise HTTPException(status_code=404, detail="History item not found")

        all_results = json.loads(row["all_results"])
        selected = next(
            (result for result in all_results if result["model"] == request.best_model),
            None,
        )
        if not selected:
            conn.close()
            raise HTTPException(status_code=422, detail="Model was not part of this run")

        cursor.execute("""
        UPDATE queries
        SET best_model = ?, best_response = ?, best_score = ?
        WHERE id = ?
        """, (
            selected["model"],
            selected.get("response", ""),
            selected.get("score", 0),
            query_id,
        ))
        conn.commit()
        conn.close()
        return {"status": "updated", "best_model": selected["model"]}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class FeedbackRequest(BaseModel):
    rating: int

@app.patch("/history/{query_id}/feedback")
def submit_feedback(query_id: int, request: FeedbackRequest):
    """Submit human feedback (1 or -1) for a history item and adjust ELO."""
    try:
        conn = AutoCloseDB()
        cursor = conn.cursor()
        cursor.execute("UPDATE queries SET user_rating = ? WHERE id = ?", (request.rating, query_id))
        
        # Apply ELO adjustment
        if request.rating != 0:
            cursor.execute("SELECT best_model FROM queries WHERE id = ?", (query_id,))
            row = cursor.fetchone()
            if row:
                model = row[0]
                elo_change = 50 if request.rating > 0 else -50
                cursor.execute("INSERT OR IGNORE INTO elo_ratings (model, elo) VALUES (?, 1200.0)", (model,))
                cursor.execute("UPDATE elo_ratings SET elo = elo + ? WHERE model = ?", (elo_change, model))
                
        conn.commit()
        conn.close()
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/history")
def clear_history():
    """Clear saved query history."""
    try:
        conn = AutoCloseDB()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM queries")
        conn.commit()
        conn.close()
        return {"status": "cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/history/{query_id}")
def delete_history_item(query_id: int):
    """Delete a single history item."""
    try:
        conn = AutoCloseDB()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM queries WHERE id = ?", (query_id,))
        conn.commit()
        conn.close()
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/history/seed")
def seed_history():
    """Append synthetic demo data for analytics preview WITHOUT deleting real history."""
    try:
        conn = AutoCloseDB()
        cursor = conn.cursor()

        import random
        from datetime import timedelta

        models = list(AgentMarketplace().MODELS.keys())
        if not models:
            models = ["gemma:2b", "qwen2.5:1.5b", "llama3.2:1b"]

        now = datetime.now()
        queries = [
            "[DEMO] Write a python script for sorting",
            "[DEMO] Explain black holes",
            "[DEMO] Compare React and Vue",
            "[DEMO] What is the capital of France?",
            "[DEMO] Summarize this article",
            "[DEMO] How to fix a leaky faucet?",
            "[DEMO] Write a sci-fi story",
            "[DEMO] Translate hello to Spanish",
            "[DEMO] What is 10 + 10?",
            "[DEMO] Give me a workout plan"
        ]

        for i in range(15):
            query = random.choice(queries)
            best_model = random.choice(models)
            best_score = random.uniform(0.6, 0.99)
            latency = random.uniform(800, 3000)
            timestamp = (now - timedelta(days=random.randint(0, 5))).isoformat()

            cursor.execute("""
            INSERT INTO queries
            (query_text, best_model, best_response, best_score, all_results, latency_ms, task_mode, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                query, best_model,
                f"[DEMO] This is a synthetic benchmark response from {best_model}.",
                best_score, "[]", latency, "Balanced", timestamp
            ))

            cursor.execute("INSERT OR IGNORE INTO elo_ratings (model, elo) VALUES (?, 1200.0)", (best_model,))
            cursor.execute("UPDATE elo_ratings SET elo = elo + ? WHERE model = ?",
                           (random.randint(5, 20), best_model))

        conn.commit()
        conn.close()
        return {"status": "seeded"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history/demo")
def clear_demo_history():
    """Delete only [DEMO]-tagged rows, leaving real history intact."""
    try:
        conn = AutoCloseDB()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM queries WHERE query_text LIKE '[DEMO]%'")
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        return {"status": "cleared", "rows_deleted": deleted}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
def get_stats(start_date: str = "", end_date: str = ""):
    """Get query statistics with optional date range filtering."""
    try:
        conn = AutoCloseDB()
        cursor = conn.cursor()

        date_filter = ""
        date_params: list = []
        if start_date:
            date_filter += " AND DATE(timestamp) >= ?"
            date_params.append(start_date)
        if end_date:
            date_filter += " AND DATE(timestamp) <= ?"
            date_params.append(end_date)

        cursor.execute(f"SELECT COUNT(*) FROM queries WHERE 1=1{date_filter}", date_params)
        total_queries = cursor.fetchone()[0]

        cursor.execute(f"""
        SELECT best_model, COUNT(*) as count
        FROM queries
        WHERE 1=1{date_filter}
        GROUP BY best_model
        """, date_params)
        model_stats = {row[0]: row[1] for row in cursor.fetchall()}
        total_wins = sum(model_stats.values())
        win_rate = {model: round((count / total_wins) * 100, 1) for model, count in model_stats.items()} if total_wins > 0 else {}

        cursor.execute(f"SELECT AVG(latency_ms), AVG(best_score) FROM queries WHERE 1=1{date_filter}", date_params)
        avg_latency_ms, avg_score = cursor.fetchone()

        cursor.execute(f"""
        SELECT DATE(timestamp) as day, COUNT(*) as count
        FROM queries
        WHERE 1=1{date_filter}
        GROUP BY DATE(timestamp)
        ORDER BY day
        LIMIT 30
        """, date_params)
        daily_queries = [
            {"day": row[0], "queries": row[1]}
            for row in cursor.fetchall()
        ]

        # ELO: gate on minimum 5 matches before a rating is considered meaningful
        ELO_MIN_MATCHES = 5
        cursor.execute("SELECT model, elo FROM elo_ratings ORDER BY elo DESC")
        elo_raw = {row[0]: round(row[1], 1) for row in cursor.fetchall()}

        elo_rankings = {}   # Models with enough data to trust
        elo_pending = {}    # Models not yet statistically meaningful
        for model, elo in elo_raw.items():
            match_count = model_stats.get(model, 0)
            if match_count >= ELO_MIN_MATCHES:
                elo_rankings[model] = {"elo": elo, "matches": match_count}
            else:
                elo_pending[model] = {"elo": elo, "matches": match_count, "needed": ELO_MIN_MATCHES - match_count}

        conn.close()

        return {
            "total_queries": total_queries,
            "model_usage": model_stats,
            "win_rate": win_rate,
            "elo_rankings": elo_rankings,
            "elo_pending": elo_pending,
            "avg_latency_ms": avg_latency_ms or 0,
            "avg_score": avg_score or 0,
            "daily_queries": daily_queries,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/hardware")
def get_hardware():
    import psutil
    import ollama
    
    try:
        mem = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=0.1)
        
        # Get active ollama models
        active_models = []
        try:
            ps_res = ollama.ps()
            if isinstance(ps_res, dict):
                raw_models = ps_res.get("models", [])
            elif hasattr(ps_res, "models"):
                raw_models = ps_res.models
            else:
                raw_models = []
            
            for m in raw_models:
                if hasattr(m, "model"):
                    name = getattr(m, "model", getattr(m, "name", str(m)))
                    size = getattr(m, "size_vram", getattr(m, "size", 0))
                elif isinstance(m, dict):
                    name = m.get("model", m.get("name", str(m)))
                    size = m.get("size_vram", m.get("size", 0))
                else:
                    name = str(m)
                    size = 0
                active_models.append({"name": name, "size_vram": size})
        except:
            pass
            
        return {
            "cpu_percent": cpu,
            "ram_used_gb": round(mem.used / (1024**3), 2),
            "ram_total_gb": round(mem.total / (1024**3), 2),
            "ram_percent": mem.percent,
            "active_ollama_models": active_models
        }
    except Exception as e:
        return {"error": str(e)}

@app.post("/hardware/unload")
def unload_models():
    """Unloads all active models from VRAM to free up system memory."""
    import ollama
    unloaded = []
    try:
        ps_res = ollama.ps()
        raw_models = []
        if isinstance(ps_res, dict):
            raw_models = ps_res.get("models", [])
        elif hasattr(ps_res, "models"):
            raw_models = ps_res.models

        for m in raw_models:
            m_name = m if isinstance(m, str) else (getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else str(m)))
            if m_name:
                try:
                    ollama.generate(model=m_name, keep_alive=0)
                    unloaded.append(m_name)
                except Exception:
                    pass
        return {"status": "success", "unloaded_models": unloaded}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.delete("/models/{model_name:path}")
def delete_model(model_name: str):
    import ollama
    try:
        ollama.delete(model_name)
        return {"status": "success", "message": f"Deleted {model_name}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class PullModelRequest(BaseModel):
    model_name: str

@app.post("/models/pull")
def pull_model(payload: PullModelRequest):
    import ollama
    from fastapi.responses import StreamingResponse
    
    def generate():
        try:
            for progress in ollama.pull(payload.model_name, stream=True):
                if isinstance(progress, dict):
                    p_dict = progress
                elif hasattr(progress, 'model_dump'):
                    p_dict = progress.model_dump()
                elif hasattr(progress, 'dict'):
                    p_dict = progress.dict()
                elif hasattr(progress, '__dict__'):
                    p_dict = progress.__dict__
                else:
                    p_dict = {"status": str(progress)}
                yield json.dumps(p_dict) + "\n"
        except Exception as e:
            yield json.dumps({"error": str(e)}) + "\n"
            
    return StreamingResponse(generate(), media_type="application/x-ndjson")


class PromptTemplateModel(BaseModel):
    title: str
    content: str

@app.get("/prompts")
def get_prompts():
    try:
        conn = AutoCloseDB()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, title, content FROM prompt_templates ORDER BY title ASC")
        rows = cursor.fetchall()
        conn.close()
        return {"templates": [dict(r) for r in rows]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/prompts")
def create_prompt(payload: PromptTemplateModel):
    try:
        conn = AutoCloseDB()
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO prompt_templates (title, content) VALUES (?, ?)", (payload.title, payload.content))
        conn.commit()
        conn.close()
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/prompts/{prompt_id}")
def delete_prompt(prompt_id: int):
    try:
        conn = AutoCloseDB()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM prompt_templates WHERE id = ?", (prompt_id,))
        conn.commit()
        conn.close()
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



# ==========================================
# OpenAI-Compatible API Gateway (/v1)
# ==========================================

@app.get("/v1/models")
def openai_models():
    """OpenAI-compatible models list endpoint."""
    models_data = get_models()
    model_list = [
        {"id": m["name"], "object": "model", "created": int(time.time()), "owned_by": "local-marketplace"}
        for m in models_data.get("models", [])
    ]
    return {"object": "list", "data": model_list}


class OpenAIMessage(BaseModel):
    role: str
    content: str

class OpenAICompletionRequest(BaseModel):
    model: str
    messages: list[OpenAIMessage]
    temperature: float | None = 0.7
    max_tokens: int | None = 1024
    stream: bool | None = False


@app.post("/v1/chat/completions")
def openai_chat_completions(req: OpenAICompletionRequest):
    """OpenAI-compatible chat completions endpoint."""
    import ollama
    client = ollama.Client(host="http://127.0.0.1:11434")
    
    formatted_msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    
    if req.stream:
        def stream_generator():
            try:
                stream = client.chat(
                    model=req.model,
                    messages=formatted_msgs,
                    options={"temperature": req.temperature, "num_predict": req.max_tokens},
                    stream=True
                )
                for chunk in stream:
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        data = {
                            "id": f"chatcmpl-{int(time.time())}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]
                        }
                        yield f"data: {json.dumps(data)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

        from fastapi.responses import StreamingResponse
        return StreamingResponse(stream_generator(), media_type="text/event-stream")
    else:
        try:
            res = client.chat(
                model=req.model,
                messages=formatted_msgs,
                options={"temperature": req.temperature, "num_predict": req.max_tokens},
                stream=False
            )
            content = res.get("message", {}).get("content", "")
            return {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": res.get("prompt_eval_count", 0),
                    "completion_tokens": res.get("eval_count", 0),
                    "total_tokens": res.get("prompt_eval_count", 0) + res.get("eval_count", 0)
                }
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

class ChatSessionRequest(BaseModel):
    title: str

@app.post("/chat/session")
def create_chat_session(req: ChatSessionRequest):
    import uuid
    session_id = str(uuid.uuid4())
    conn = AutoCloseDB()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO chat_sessions (id, title) VALUES (?, ?)", (session_id, req.title))
    conn.commit()
    conn.close()
    return {"id": session_id, "title": req.title}

@app.get("/chat/sessions")
def get_chat_sessions():
    conn = AutoCloseDB()
    cursor = conn.cursor()
    cursor.execute("SELECT id, title, timestamp FROM chat_sessions ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1], "timestamp": r[2]} for r in rows]

class ChatMessageRequest(BaseModel):
    session_id: str
    role: str
    content: str
    metadata: str | None = None

@app.post("/chat/message")
def add_chat_message(req: ChatMessageRequest):
    conn = AutoCloseDB()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO chat_messages (session_id, role, content, metadata) VALUES (?, ?, ?, ?)", 
                   (req.session_id, req.role, req.content, req.metadata))
    conn.commit()
    conn.close()
    return {"status": "ok"}

@app.get("/chat/session/{session_id}/messages")
def get_chat_messages(session_id: str):
    conn = AutoCloseDB()
    cursor = conn.cursor()
    cursor.execute("SELECT id, role, content, metadata, timestamp FROM chat_messages WHERE session_id = ? ORDER BY timestamp ASC", (session_id,))
    rows = cursor.fetchall()
    conn.close()
    return [{"id": r[0], "role": r[1], "content": r[2], "metadata": r[3], "timestamp": r[4]} for r in rows]

@app.delete("/chat/session/{session_id}")
def delete_chat_session(session_id: str):
    conn = AutoCloseDB()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    cursor.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()
    return {"status": "deleted"}

class ChatStreamRequest(BaseModel):
    model: str
    query_text: str
    task_mode: str = "Balanced"
    temperature: float | None = 0.6
    max_tokens: int | None = 1024
    custom_system_prompt: str | None = None
    history_messages: list | None = None
    use_web_search: bool = False
    images: list | None = None
    model_params: dict | None = None
    use_cloud: bool = False
    cloud_provider: str | None = None
    cloud_base_url: str | None = None
    cloud_api_key: str | None = None

@app.post("/chat/stream")
def stream_chat(req: ChatStreamRequest):
    from fastapi.responses import StreamingResponse
    from agents import LocalLLMRunner
    
    runner = LocalLLMRunner(
        req.model, 
        use_cloud=req.use_cloud, 
        cloud_base_url=req.cloud_base_url, 
        cloud_api_key=req.cloud_api_key
    )
    generator = runner.stream_run(
        query_text=req.query_text,
        task_mode=req.task_mode,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        custom_system_prompt=req.custom_system_prompt,
        history_messages=req.history_messages,
        images=req.images,
        use_web_search=req.use_web_search
    )
    
    def event_stream():
        try:
            for chunk in generator:
                yield chunk
        except Exception as e:
            yield f"\n\n[Error from LLM Runner: {str(e)}]"
            
    return StreamingResponse(event_stream(), media_type="text/plain")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)






