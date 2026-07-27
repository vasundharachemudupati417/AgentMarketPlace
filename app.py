import json
import urllib.parse
from rag import SimpleRAG
from guardrails import GuardrailsPipeline

import requests
import streamlit as st


st.set_page_config(page_title="Agent Market Place", page_icon="🤖", layout="wide")

API_URL = "http://localhost:8000"
DEFAULT_MODELS = ["gemma:2b", "qwen2.5:1.5b", "llama3.2:1b"]
DEFAULT_TIMEOUT_SECONDS = 240
TASK_MODES = [
    "Balanced",
    "Coding",
    "Creative",
    "Summarize",
    "Reasoning",
    "Fast Answer",
    "Low Resource",
]

st.markdown(
    """
    <style>
    /* ===== ANTI-FLICKER: Override EVERY Streamlit rerun fade ===== */
    html, body, #root, .stApp,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewBlockContainer"],
    [data-testid="stMain"],
    [data-testid="stVerticalBlock"],
    [data-testid="stHorizontalBlock"],
    section[data-testid="stSidebar"],
    div[data-stale="true"] {
        opacity: 1 !important;
        filter: none !important;
        transition: none !important;
        animation: none !important;
        -webkit-animation: none !important;
    }
    
    /* Hide the 'Running...' indicator in top right */
    div[data-testid="stStatusWidget"] {
        display: none !important;
        visibility: hidden !important;
    }

    html, body, [class*="css"] {
        font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    .block-container {
        max-width: 1320px;
        padding-bottom: 2rem;
    }

    [data-testid="stSidebar"] {
        background: #f5f7fb;
        border-right: 1px solid #e4e7ee;
    }

    .app-title {
        font-size: 28px;
        line-height: 1.15;
        font-weight: 700;
        margin-bottom: 4px;
        color: #111827;
    }

    .app-subtitle {
        color: #64748b;
        font-size: 14px;
        margin-bottom: 18px;
    }

    .section-label {
        color: #475569;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: .04em;
        text-transform: uppercase;
        margin: 18px 0 8px;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        border-radius: 999px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 700;
        background: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
    }

    .status-pill.warn {
        background: #fef3c7;
        color: #92400e;
        border-color: #fde68a;
    }

    .empty-panel {
        border: 1px dashed #cbd5e1;
        border-radius: 8px;
        padding: 20px;
        color: #64748b;
        background: #f8fafc;
    }

    .best-answer {
        border-left: 4px solid #2563eb;
        background: #f8fafc;
        padding: 16px 18px;
        border-radius: 8px;
        margin-top: 10px;
    }

    .model-card {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
        background: #ffffff;
    }

    .model-card strong {
        color: #0f172a;
    }

    .fine-print {
        color: #64748b;
        font-size: 13px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 28px;
    }

    /* ===== ARTIFACT PANEL ===== */
    /* Break out of Streamlit stacking context */
    div[data-testid="stMarkdownContainer"]:has(#artifact-panel),
    div[data-testid="element-container"]:has(#artifact-panel),
    div[data-testid="stVerticalBlock"]:has(#artifact-panel) {
        z-index: 999999 !important;
    }

    #artifact-panel {
        position: fixed;
        top: 56px;
        right: 0;
        width: 48vw;
        height: calc(100vh - 56px);
        background: #0d0e12;
        border-left: 1px solid #1f222e;
        z-index: 999999 !important;
        display: flex;
        flex-direction: column;
        box-shadow: -12px 0 50px rgba(0,0,0,0.65);
        font-family: 'Outfit', 'Inter', system-ui, sans-serif;
        animation: slideInRight 0.28s cubic-bezier(0.25, 0.46, 0.45, 0.94);
    }
    @keyframes slideInRight {
        from { transform: translateX(100%); opacity: 0; }
        to   { transform: translateX(0);   opacity: 1; }
    }
    #artifact-panel-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 14px 20px;
        background: #13151b;
        border-bottom: 1px solid #1f222e;
        flex-shrink: 0;
    }
    #artifact-panel-title {
        font-weight: 600;
        font-size: 14px;
        color: #f8fafc;
        letter-spacing: 0.02em;
    }
    #artifact-panel-actions {
        display: flex;
        gap: 8px;
        align-items: center;
    }
    #artifact-panel-actions button {
        background: rgba(255, 255, 255, 0.05);
        color: #e2e8f0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 6px;
        padding: 5px 12px;
        font-size: 11px;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.15s ease;
    }
    #artifact-panel-actions button:hover { 
        background: #4f46e5; 
        color: #fff;
        border-color: #6366f1;
        box-shadow: 0 0 10px rgba(79, 70, 229, 0.3);
    }
    #artifact-panel-actions .close-btn {
        background: transparent;
        border: none;
        color: #94a3b8;
        font-size: 15px;
        padding: 4px 8px;
        border-radius: 4px;
    }
    #artifact-panel-actions .close-btn:hover { 
        background: rgba(239, 68, 68, 0.15); 
        color: #ef4444;
        box-shadow: none;
    }
    #artifact-panel-body {
        flex: 1;
        overflow: hidden;
        display: flex;
        flex-direction: column;
    }
    #artifact-panel-body iframe {
        flex: 1;
        border: none;
        width: 100%;
        height: 100%;
        background: #fff;
    }
    #artifact-code-body {
        flex: 1;
        overflow-y: auto;
        padding: 20px;
        background: #090a0f;
    }
    #artifact-code-body textarea, #artifact-code-body pre {
        margin: 0;
        white-space: pre;
        word-break: normal;
        font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', Consolas, monospace;
        font-size: 13.5px;
        line-height: 1.6;
        color: #e2e8f0;
        background: transparent;
        border: none;
        width: 100%;
        height: calc(100vh - 100px);
        resize: none;
        outline: none;
    }
    #artifact-code-body textarea::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    #artifact-code-body textarea::-webkit-scrollbar-track {
        background: #090a0f;
    }
    #artifact-code-body textarea::-webkit-scrollbar-thumb {
        background: #1f222e;
        border-radius: 4px;
    }
    #artifact-code-body textarea::-webkit-scrollbar-thumb:hover {
        background: #4f46e5;
    }
    /* Shrink main content when panel is open */
    body.artifact-panel-open .block-container {
        max-width: calc(52vw - 280px) !important;
        padding-right: 0 !important;
    }
    .artifact-open-btn {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: #fff !important;
        border: none;
        border-radius: 6px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 600;
        cursor: pointer;
        text-decoration: none;
        margin-top: 6px;
        transition: opacity 0.15s;
    }
    .artifact-open-btn:hover { opacity: 0.85; }
    
    .hidden-close-btn-container { display: none !important; }
    div.element-container:has(.hidden-close-btn-container),
    div.element-container:has(> .hidden-close-btn-container) + div.element-container,
    div.element-container:has(> .hidden-close-btn-container) + div {
        display: none !important;
    }
    #artifact-panel-actions {
        position: absolute;
        top: 10px;
        right: 15px;
        z-index: 9999;
    }
    #artifact-panel-actions button.close-btn {
        background: transparent;
        border: none;
        color: #999;
        font-size: 16px;
        cursor: pointer;
    }
    #artifact-panel-actions button.close-btn:hover {
        color: #fff;
    }
</style>
    """,
    unsafe_allow_html=True,
)

def inject_theme_css():
    theme = st.session_state.get("app_theme", "Default (Light)")
    if theme == "Dark Mode":
        st.markdown("""<style>
            .stApp { background-color: #0f172a !important; color: #f8fafc !important; }
            .model-card, .best-answer, .empty-panel, [data-testid="stSidebar"] { background-color: #1e293b !important; color: #f1f5f9 !important; border-color: #334155 !important; }
            .app-title, .app-subtitle, .section-label, div[data-testid="stMarkdownContainer"] p, .model-card strong { color: #f1f5f9 !important; }
            textarea, input { background-color: #334155 !important; color: #f8fafc !important; border-color: #475569 !important; }
        </style>""", unsafe_allow_html=True)
    elif theme == "Minimalist":
        st.markdown("""<style>
            .stApp { background-color: #ffffff !important; font-family: 'Helvetica Neue', sans-serif !important; }
            .model-card, .best-answer, .empty-panel { border: none !important; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
        </style>""", unsafe_allow_html=True)
    elif theme == "Hacker":
        st.markdown("""<style>
            .stApp { background-color: #000000 !important; color: #00ff00 !important; font-family: 'Courier New', Courier, monospace !important; }
            .model-card, .best-answer, .empty-panel, [data-testid="stSidebar"] { background-color: #111 !important; color: #00ff00 !important; border: 1px solid #00ff00 !important; }
            .app-title, .app-subtitle, .section-label, div[data-testid="stMarkdownContainer"] p, .model-card strong { color: #00ff00 !important; }
            textarea, input { background-color: #000 !important; color: #0f0 !important; border-color: #0f0 !important; font-family: 'Courier New', Courier, monospace !important; }
            button { border: 1px solid #0f0 !important; background: #000 !important; color: #0f0 !important; }
        </style>""", unsafe_allow_html=True)

if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Default (Light)"
inject_theme_css()



@st.cache_data(ttl=30, show_spinner=False)
def fetch_json(path, timeout=8):
    try:
        response = requests.get(f"{API_URL}{path}", timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def post_query(payload, timeout):
    response = requests.post(f"{API_URL}/query", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()

def fetch_prompts():
    res = fetch_json("/prompts")
    if res and "templates" in res:
        return {t["title"]: t["content"] for t in res["templates"]}
    return {}

def load_catalog():
    try:
        with open("catalog.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return {"categories": []}

def delete_prompt(prompt_id):
    try:
        requests.delete(f"{API_URL}/prompts/{prompt_id}", timeout=5)
    except: pass

def create_prompt(title, content):
    try:
        requests.post(f"{API_URL}/prompts", json={"title": title, "content": content}, timeout=5)
    except: pass

import re

def format_model_name(name):
    if not name:
        return ""
    if ":" in name:
        base, tag = name.split(":", 1)
        # Capitalize base, add space before numbers in base if missing
        base = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', base).title()
        return f"{base} ({tag.upper()})"
    return name.title()

def stream_query(payload, timeout):
    # Map payload to match ChatStreamRequest schema
    model = payload["models"][0]
    temp = payload.get("temperature", 0.6)
    tokens = payload.get("max_tokens", 1024)
    
    if payload.get("model_params") and model in payload["model_params"]:
        temp = payload["model_params"][model].get("temperature", temp)
        tokens = payload["model_params"][model].get("max_tokens", tokens)
        
    chat_payload = {
        "model": model,
        "query_text": payload["query_text"],
        "task_mode": payload.get("task_mode", "Balanced"),
        "temperature": temp,
        "max_tokens": tokens,
        "custom_system_prompt": payload.get("custom_system_prompt"),
        "history_messages": payload.get("messages", []),
        "use_web_search": payload.get("use_web_search", False),
        "use_cloud": payload.get("use_cloud", False),
        "cloud_provider": payload.get("cloud_provider"),
        "cloud_base_url": payload.get("cloud_base_url"),
        "cloud_api_key": payload.get("cloud_api_key")
    }
    try:
        response = requests.post(f"{API_URL}/chat/stream", json=chat_payload, stream=True, timeout=timeout)
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=1024, decode_unicode=True):
            if chunk:
                yield chunk
    except (requests.exceptions.RequestException, requests.exceptions.Timeout) as e:
        fallback_model = "qwen2.5:0.5b"
        if model != fallback_model:
            import streamlit as st
            st.toast(f"⚠️ Model {model} failed or timed out. Falling back to {fallback_model}...", icon="🔄")
            chat_payload["model"] = fallback_model
            fallback_response = requests.post(f"{API_URL}/chat/stream", json=chat_payload, stream=True, timeout=120)
            fallback_response.raise_for_status()
            for chunk in fallback_response.iter_content(chunk_size=1024, decode_unicode=True):
                if chunk:
                    yield chunk
        else:
            raise e

def stream_benchmark(payload, timeout):
    try:
        response = requests.post(f"{API_URL}/query", json=payload, stream=True, timeout=timeout)
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass
    except (requests.exceptions.RequestException, requests.exceptions.Timeout) as e:
        import streamlit as st
        st.error(f"Benchmark stream interrupted or timed out: {e}")
        yield {"status": "error", "detail": str(e)}


def load_history(limit=50, search=""):
    try:
        params = {"limit": limit}
        if search:
            params["search"] = search
        response = requests.get(f"{API_URL}/history", params=params, timeout=8)
        if response.ok:
            return response.json().get("history", [])
    except Exception:
        pass
    return []

def delete_history(query_id):
    try:
        requests.delete(f"{API_URL}/history/{query_id}", timeout=5)
        return True
    except Exception:
        return False

def clear_history():
    try:
        response = requests.delete(f"{API_URL}/history", timeout=8)
        response.raise_for_status()
        return True
    except Exception:
        return False

def seed_history():
    try:
        requests.post(f"{API_URL}/history/seed", timeout=8)
        return True
    except Exception:
        return False

def submit_feedback(query_id, rating):
    try:
        response = requests.patch(f"{API_URL}/history/{query_id}/feedback", json={"rating": rating}, timeout=5)
        return response.ok
    except Exception:
        return False

def fetch_history_detail(query_id):
    try:
        res = requests.get(f"{API_URL}/history/{query_id}", timeout=5)
        if res.ok:
            return res.json()
    except: pass
    return None

def get_routing(query, mode):
    try:
        res = requests.post(f"{API_URL}/route", json={"query_text": query, "task_mode": mode}, timeout=8)
        return res.json().get("best_model") if res.ok else "auto"
    except Exception:
        return "auto"

def load_chat_sessions(search=""):
    try:
        res = requests.get(f"{API_URL}/chat/sessions", timeout=8)
        if res.ok:
            sessions = res.json()
            if search:
                sessions = [s for s in sessions if search.lower() in s.get("title", "").lower()]
            return sessions
    except Exception:
        pass
    return []

import os

WORKSPACES_FILE = "workspaces.json"
PERSONAS_FILE = "personas.json"

DEFAULT_PERSONAS = {
    "💻 Coding Assistant": {
        "model": "gemma:2b",
        "prompt": "You are an expert software engineer. Write clean, modular, and efficient code.",
        "temperature": 0.2,
        "max_tokens": 2048
    },
    "✍️ Concise Editor": {
        "model": "gemma:2b",
        "prompt": "You are a professional editor. Improve grammar, tone, and conciseness.",
        "temperature": 0.3,
        "max_tokens": 1024
    },
    "🧠 Brainstormer": {
        "model": "gemma:2b",
        "prompt": "You are a creative strategist. Provide innovative, structured ideas.",
        "temperature": 0.8,
        "max_tokens": 2048
    }
}

def load_personas():
    try:
        if os.path.exists(PERSONAS_FILE):
            with open(PERSONAS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data:
                    return data
    except Exception:
        pass
    return DEFAULT_PERSONAS

def save_personas(data):
    try:
        with open(PERSONAS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    except Exception:
        pass

def load_workspaces():
    try:
        if os.path.exists(WORKSPACES_FILE):
            with open(WORKSPACES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {"Default": {"system_prompt": "", "pinned_files": []}}

def save_workspaces(data):
    try:
        with open(WORKSPACES_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    except Exception:
        pass

def create_session(title):
    try:
        res = requests.post(f"{API_URL}/chat/session", json={"title": title}, timeout=5)
        if res.ok:
            return res.json().get("id")
    except: pass
    return None

def save_message(session_id, role, content, metadata=None):
    try:
        payload = {
            "session_id": session_id,
            "role": role,
            "content": content
        }
        if metadata:
            payload["metadata"] = json.dumps(metadata)
        requests.post(f"{API_URL}/chat/message", json=payload, timeout=5)
    except: pass

def fetch_session_messages(session_id):
    try:
        res = requests.get(f"{API_URL}/chat/session/{session_id}/messages", timeout=5)
        if res.ok:
            return res.json()
    except: pass
    return []

def delete_chat_session(session_id):
    try:
        res = requests.delete(f"{API_URL}/chat/session/{session_id}", timeout=5)
        return res.ok
    except:
        return False



def load_stats(start_date: str = "", end_date: str = ""):
    params = ""
    if start_date:
        params += f"?start_date={start_date}"
        if end_date:
            params += f"&end_date={end_date}"
    elif end_date:
        params += f"?end_date={end_date}"
    return fetch_json(f"/stats{params}") or {}

def load_hardware():
    return fetch_json("/hardware") or {}

def fetch_ui_config():
    return fetch_json("/config") or {}

def save_ui_config(config_dict):
    try:
        requests.post(f"{API_URL}/config", json=config_dict, timeout=5)
    except Exception:
        pass

def clear_demo_data():
    try:
        requests.delete(f"{API_URL}/history/demo", timeout=8)
        return True
    except Exception:
        return False

# Fix 11: Model descriptions for known model families
MODEL_DESCRIPTIONS = {
    "gemma": "🧠 Google's Gemma — well-rounded, good at reasoning",
    "qwen": "⚡ Alibaba Qwen — fast, strong at coding & math",
    "llama": "🦙 Meta LLaMA — versatile, great general-purpose model",
    "mistral": "🌀 Mistral — efficient, excellent instruction following",
    "phi": "🔬 Microsoft Phi — compact but surprisingly capable",
    "deepseek": "🔍 DeepSeek — strong coder, excels at reasoning",
    "codellama": "💻 Code LLaMA — specialized for programming tasks",
    "vicuna": "💬 Vicuna — optimized for conversation & chat",
    "orca": "🐋 Orca — fine-tuned for step-by-step reasoning",
    "solar": "☀️ Solar — strong multilingual performance",
}

def get_model_description(model_name: str) -> str:
    lower = model_name.lower()
    for key, desc in MODEL_DESCRIPTIONS.items():
        if key in lower:
            return desc
    return "🤖 Local LLM via Ollama"

def get_available_models():
    # In Cloud Mode, return actual supported Groq model IDs
    if st.session_state.get("use_cloud"):
        return [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "llama3-8b-8192",
            "llama3-70b-8192",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ]
    health = st.session_state.health_info
    if health.get("available_benchmark_models"):
        return health["available_benchmark_models"]

    models_data = fetch_json("/models") or {}
    models = [item["name"] for item in models_data.get("models", [])]
    return models or DEFAULT_MODELS


def best_default_model(models):
    if "gemma:2b" in models:
        return ["gemma:2b"]
    return models[:1]


def build_export_payload():
    if not st.session_state.latest_results:
        return None
    return {
        "query_text": st.session_state.last_query,
        "task_mode": st.session_state.task_mode,
        "selected_models": st.session_state.selected_models,
        "best_model": st.session_state.best_model,
        "best_response": st.session_state.best_response,
        "results": st.session_state.latest_results,
    }


def build_markdown_export(payload):
    if not payload:
        return ""
    lines = [
        "# Local AI Agent Benchmark Export",
        f"\n## Query\n{payload['query_text']}",
        f"\n## Task mode\n{payload['task_mode']}",
        f"\n## Selected models\n{', '.join(payload['selected_models'])}",
        f"\n## Best model\n{payload['best_model']}",
        f"\n## Best response\n{payload['best_response']}",
        "\n## Model results",
    ]
    for result in payload["results"]:
        lines.extend(
            [
                f"\n### {result['model']}",
                f"- Score: {result['score']}",
                f"- Latency: {round(result['latency'], 2)} ms",
                f"- Tokens: {result['tokens']}",
                f"- Success: {result['success']}",
                f"\n{result['response']}",
            ]
        )
    return "\n".join(lines)

def build_html_export(payload):
    try:
        from markdown_it import MarkdownIt
        md = MarkdownIt('commonmark')
        md_text = build_markdown_export(payload)
        html_body = md.render(md_text)
    except ImportError:
        html_body = f"<pre>{build_markdown_export(payload)}</pre>"
    
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Benchmark Report</title>
<style>
    body {{ font-family: 'Inter', 'Helvetica Neue', sans-serif; line-height: 1.6; color: #333; max-width: 900px; margin: 40px auto; padding: 20px; background-color: #f9fafb; }}
    h1 {{ color: #1e3a8a; border-bottom: 2px solid #1e3a8a; padding-bottom: 10px; }}
    h2 {{ color: #2563eb; margin-top: 30px; }}
    h3 {{ color: #4338ca; margin-top: 25px; }}
    pre {{ background: #1e293b; color: #f8fafc; padding: 15px; border-radius: 8px; overflow-x: auto; }}
    code {{ font-family: 'Fira Code', monospace; font-size: 14px; }}
    .container {{ background: white; padding: 40px; border-radius: 12px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }}
</style>
</head>
<body>
<div class="container">
{html_body}
</div>
</body>
</html>
"""
    return html


def reset_chat():
    st.session_state.messages = []
    st.session_state.latest_results = []
    st.session_state.best_model = ""
    st.session_state.best_response = ""
    st.session_state.last_query = ""
    st.session_state.selected_history_item = None
    st.session_state.current_session_id = None
    st.session_state.redirect_to_chat = True
    if "main_file_uploader" in st.session_state:
        del st.session_state["main_file_uploader"]


def rerun_app():
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def restore_history_item(detail):
    if not detail:
        return
    st.session_state.selected_history_item = detail
    st.session_state.messages = detail.get("messages", [])
    st.session_state.chat_session_id = detail.get("id")
    rerun_app()


def refresh_runtime_state():
    st.session_state.health_info = fetch_json("/health") or {}
    st.session_state.available_models = get_available_models()
    if not st.session_state.selected_models:
        st.session_state.selected_models = best_default_model(st.session_state.available_models)
    # Only filter selected_models if NOT in auto mode
    if "auto" not in st.session_state.selected_models:
        st.session_state.selected_models = [
            model
            for model in st.session_state.selected_models
            if model in st.session_state.available_models
        ]
        if not st.session_state.selected_models:
            st.session_state.selected_models = best_default_model(st.session_state.available_models)

if "prompt_templates" not in st.session_state:
    st.session_state.prompt_templates = fetch_prompts()

# Always refresh health info on page load so cloud-mode toggle is reflected immediately
st.session_state.health_info = fetch_json("/health") or {}

# Always refresh available_models too so Cloud Mode model list is always up to date
st.session_state.available_models = get_available_models()

if "selected_models" not in st.session_state:
    st.session_state.selected_models = best_default_model(st.session_state.available_models)

if "task_mode" not in st.session_state:
    st.session_state.task_mode = "Balanced"

if "ui_config_loaded" not in st.session_state:
    config = fetch_ui_config()
    st.session_state.per_model_timeout = config.get("per_model_timeout", DEFAULT_TIMEOUT_SECONDS)
    st.session_state.custom_system_prompt = config.get("custom_system_prompt", "")
    st.session_state.temperature = config.get("temperature", 0.7)
    st.session_state.max_tokens = config.get("max_tokens", 1024)
    st.session_state.use_cloud = config.get("use_cloud", False)
    st.session_state.cloud_provider = config.get("cloud_provider", "Groq")
    st.session_state.cloud_base_url = config.get("cloud_base_url", "https://api.groq.com/openai/v1")
    st.session_state.cloud_api_key = config.get("cloud_api_key", "")
    st.session_state.ui_config_loaded = True

if "personas" not in st.session_state:
    st.session_state.personas = load_personas()

if "workspaces" not in st.session_state:
    st.session_state.workspaces = load_workspaces()

if "active_workspace" not in st.session_state:
    st.session_state.active_workspace = "Default"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "latest_results" not in st.session_state:
    st.session_state.latest_results = []

if "best_model" not in st.session_state:
    st.session_state.best_model = ""

if "best_response" not in st.session_state:
    st.session_state.best_response = ""

if "last_query" not in st.session_state:
    st.session_state.last_query = ""

if "history_search" not in st.session_state:
    st.session_state.history_search = ""


if "history_items" not in st.session_state:
    st.session_state.history_items = load_history()

if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = load_chat_sessions()

if "selected_history_item" not in st.session_state:
    st.session_state.selected_history_item = None

if "stats_info" not in st.session_state:
    st.session_state.stats_info = load_stats()

if "hardware_info" not in st.session_state:
    st.session_state.hardware_info = load_hardware()

if "active_artifact" not in st.session_state:
    st.session_state.active_artifact = None  # dict: {type, content, title, language}

if "follow_ups" not in st.session_state:
    st.session_state.follow_ups = []

if "partial_text" not in st.session_state:
    st.session_state.partial_text = ""

if "generation_in_progress" not in st.session_state:
    st.session_state.generation_in_progress = False

# Handle Stop Generation intercept
if st.session_state.get("stop_gen_btn") and st.session_state.get("generation_in_progress"):
    st.session_state.generation_in_progress = False
    final_text = st.session_state.get("partial_text", "")
    if not final_text:
        final_text = "*(Generation stopped by user)*"
    else:
        final_text += " *(Stopped by user)*"
        
    msg_obj = {"role": "assistant", "content": final_text}
    if st.session_state.get("current_session_id"):
        save_message(st.session_state.current_session_id, "assistant", final_text)
    st.session_state.messages.append(msg_obj)
    st.session_state.partial_text = ""
    st.session_state.chat_sessions = load_chat_sessions()
    st.session_state.stop_gen_btn = False

refresh_runtime_state()


with st.sidebar:
    st.markdown("<div class='app-title'>Agent Console</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='app-subtitle'>Prototype: local model benchmarking and response comparison.</div>",
        unsafe_allow_html=True,
    )

    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        reset_chat()
        st.session_state.show_reset_success = True
        rerun_app()

    compare_all = st.toggle(
        "Compare multiple models",
        value=len(st.session_state.selected_models) > 1 and "auto" not in st.session_state.selected_models,
        help="Turn this on for benchmarking. Leave it off for faster chat.",
    )
    
    blind_test_mode = False
    if compare_all:
        blind_test_mode = st.toggle("Blind Test Mode", value=st.session_state.get("blind_test_mode", False), help="Hide model names until you vote for the best response.")
        st.session_state.blind_test_mode = blind_test_mode

    auto_pilot = st.toggle(
        "Auto-Pilot Routing",
        value="auto" in st.session_state.selected_models,
        help="Automatically select the best agent for the task.",
    )
    
    use_web_search = st.toggle(
        "🌐 Live Web Search",
        value=st.session_state.get("use_web_search", False),
        help="Silently fetch the latest info from the internet before answering."
    )
    st.session_state.use_web_search = use_web_search
    
    use_voice_output = st.toggle(
        "🎙️ Voice Assistant (TTS)",
        value=st.session_state.get("use_voice_output", False),
        help="Generate and play spoken audio for the AI's responses."
    )
    st.session_state.use_voice_output = use_voice_output

    use_agent_chaining = st.toggle(
        "🔗 Multi-Agent Pipeline",
        value=st.session_state.get("use_agent_chaining", False),
        help="Run selected models sequentially. The output of Model A feeds into Model B as context."
    )
    st.session_state.use_agent_chaining = use_agent_chaining

    if auto_pilot:
        st.session_state.selected_models = ["auto"]
        st.caption("🤖 **Auto-Pilot Active:** The AI router will automatically choose the best model for your query.")
    elif compare_all:
        models = [m for m in st.session_state.selected_models if m != "auto"]
        if not models:
            models = st.session_state.available_models
        st.session_state.selected_models = st.multiselect(
            "Select models to run",
            options=st.session_state.available_models,
            default=[m for m in st.session_state.selected_models if m in st.session_state.available_models] if "auto" not in st.session_state.selected_models else st.session_state.available_models[:1],
            format_func=format_model_name,
            label_visibility="collapsed"
        )
    else:
        current = st.session_state.selected_models[0] if st.session_state.selected_models else ""
        selected = st.selectbox(
            "Select model",
            options=st.session_state.available_models,
            index=st.session_state.available_models.index(current)
            if current in st.session_state.available_models
            else 0,
            format_func=format_model_name,
        )
        st.session_state.selected_models = [selected]
        st.caption(get_model_description(selected))

    st.markdown("<div class='section-label'>Prompt Templates</div>", unsafe_allow_html=True)
    selected_template = st.selectbox(
        "Templates",
        options=["Select a template..."] + list(st.session_state.prompt_templates.keys()),
        label_visibility="collapsed"
    )
    
    # Store selected template to use in chat input
    if selected_template != "Select a template...":
        st.session_state.custom_system_prompt = st.session_state.prompt_templates.get(selected_template, "")
    else:
        # Only clear if it exactly matches a template, or we could just leave it alone
        pass

    st.markdown("<div class='section-label'>Project Workspaces</div>", unsafe_allow_html=True)
    workspace_names = list(st.session_state.workspaces.keys())
    workspace_options = workspace_names + ["+ Create New Workspace"]
    
    selected_workspace = st.selectbox(
        "Workspace",
        options=workspace_options,
        index=workspace_names.index(st.session_state.active_workspace) if st.session_state.active_workspace in workspace_names else 0,
        label_visibility="collapsed"
    )

    if selected_workspace == "+ Create New Workspace":
        with st.form("new_workspace_form"):
            new_ws_name = st.text_input("Workspace Name")
            if st.form_submit_button("Create"):
                if new_ws_name and new_ws_name not in st.session_state.workspaces:
                    st.session_state.workspaces[new_ws_name] = {"system_prompt": "", "pinned_files": []}
                    save_workspaces(st.session_state.workspaces)
                    st.session_state.active_workspace = new_ws_name
                    st.toast(f"Created workspace {new_ws_name}!")
                    rerun_app()
                else:
                    st.error("Invalid or duplicate name.")
    else:
        st.session_state.active_workspace = selected_workspace
        with st.expander(f"📁 Manage '{selected_workspace}'", expanded=False):
            ws_data = st.session_state.workspaces[selected_workspace]
            new_sys_prompt = st.text_area("System Prompt", value=ws_data.get("system_prompt", ""), height=100)
            st.caption("Pinned Files:")
            pinned = ws_data.get("pinned_files", [])
            
            def estimate_tokens(text: str) -> int:
                return int(len(text.replace(" ", "  ").split()) * 1.3)
                
            total_tokens = estimate_tokens(new_sys_prompt)
            files_to_remove = []
            
            if pinned:
                for p in pinned:
                    col_f, col_b = st.columns([0.85, 0.15])
                    with col_f:
                        st.markdown(f"📄 `{p}`")
                    with col_b:
                        if st.button("❌", key=f"del_{p}"):
                            files_to_remove.append(p)
                    
                    if os.path.exists(p) and not p.lower().endswith((".png", ".jpg", ".jpeg")):
                        try:
                            if p.lower().endswith(".pdf"):
                                import pypdf
                                pdf_reader = pypdf.PdfReader(p)
                                text = "\n".join([page.extract_text() or "" for page in pdf_reader.pages])
                                total_tokens += estimate_tokens(text)
                            else:
                                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                                    total_tokens += estimate_tokens(f.read())
                        except Exception:
                            pass
            else:
                st.markdown("*(None)*")
                
            if files_to_remove:
                for f in files_to_remove:
                    pinned.remove(f)
                ws_data["pinned_files"] = pinned
                st.session_state.workspaces[selected_workspace] = ws_data
                save_workspaces(st.session_state.workspaces)
                st.rerun()
                
            st.caption(f"🧠 Context Size: ~{total_tokens} tokens")
            st.progress(min(total_tokens / 8192, 1.0))
                
            new_pin = st.text_input("Pin a local file (absolute path)")
            
            if st.button("Save Workspace"):
                ws_data["system_prompt"] = new_sys_prompt
                if new_pin and os.path.exists(new_pin):
                    if new_pin not in pinned:
                        pinned.append(new_pin)
                elif new_pin:
                    st.toast(f"⚠️ Could not find file: {new_pin}")
                ws_data["pinned_files"] = pinned
                st.session_state.workspaces[selected_workspace] = ws_data
                save_workspaces(st.session_state.workspaces)
                st.toast("Workspace saved!")
                rerun_app()

    st.markdown("---")
    health = st.session_state.health_info
    if health.get("ollama_connected"):
        if health.get("warmup_complete", True):
            st.markdown("<span class='status-pill'>Ready</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='status-pill warn'>🔥 Warming up models...</span>", unsafe_allow_html=True)
            st.caption("First query may be slower while models load into memory.")
        st.caption(
            f"{health.get('benchmark_models_available', 0)} / "
            f"{health.get('benchmark_models_configured', 0)} benchmark models available"
        )
    else:
        st.markdown("<span class='status-pill warn'>Needs attention</span>", unsafe_allow_html=True)
        st.caption(health.get("error", "Backend or Ollama is not reachable."))
    with st.expander("💻 Hardware Monitor", expanded=False):
        hw = st.session_state.hardware_info
        if "error" in hw or not hw:
            st.caption("Hardware stats unavailable.")
            if st.button("Retry"):
                st.session_state.hardware_info = load_hardware()
                rerun_app()
        else:
            st.caption("Live System Resources")
            cpu = hw.get("cpu_percent", 0)
            ram_pct = hw.get("ram_percent", 0)
            st.progress(cpu / 100.0, text=f"CPU Usage: {cpu}%")
            st.progress(ram_pct / 100.0, text=f"RAM: {hw.get('ram_used_gb', 0)}GB / {hw.get('ram_total_gb', 0)}GB ({ram_pct}%)")
            active = hw.get("active_ollama_models", [])
            if active:
                st.caption(f"🔥 VRAM loaded models: {len(active)}")
                for m in active:
                    if isinstance(m, dict):
                        st.markdown(f"- `{m.get('name', 'Unknown')}` ({round(m.get('size_vram', 0) / 1024**3, 2)} GB)")
                    else:
                        st.markdown(f"- `{m}` (Unknown GB)")
            else:
                st.caption("No models currently loaded in VRAM.")
            
            if st.button("🧹 Flush Idle VRAM Models", width='stretch', help="Unload models from GPU VRAM to free system memory"):
                try:
                    res = requests.post(f"{API_URL}/hardware/unload", timeout=5).json()
                    unloaded_list = res.get("unloaded_models", [])
                    if unloaded_list:
                        st.toast(f"Unloaded from VRAM: {', '.join(unloaded_list)}")
                    else:
                        st.toast("VRAM is clear.")
                    st.session_state.hardware_info = load_hardware()
                    rerun_app()
                except Exception as e:
                    st.error(f"Failed to flush VRAM: {e}")

            if st.button("🔄 Refresh Hardware", width='stretch'):
                st.session_state.hardware_info = load_hardware()
                rerun_app()


    with st.expander("🕒 Chat History", expanded=False):
        st.session_state.history_search = st.text_input(
            "Search chats",
            value=st.session_state.history_search,
            label_visibility="collapsed",
            placeholder="Search history",
        )
        hist_col, clear_col = st.columns(2)
        with hist_col:
            if st.button("Refresh", width='stretch'):
                st.session_state.chat_sessions = load_chat_sessions(search=st.session_state.history_search)
                rerun_app()
        with clear_col:
            if st.button("Clear", width='stretch'):
                # We will clear all chat sessions
                for s in st.session_state.chat_sessions:
                    delete_chat_session(s["id"])
                st.session_state.chat_sessions = []
                reset_chat()
                rerun_app()

        if st.session_state.history_search.strip():
            st.session_state.chat_sessions = load_chat_sessions(search=st.session_state.history_search)

    if st.session_state.chat_sessions:
        # Fix 14: Group history by date
        from datetime import datetime, date, timedelta
        today = date.today()
        yesterday = today - timedelta(days=1)
        this_week_start = today - timedelta(days=today.weekday())

        groups = {"Today": [], "Yesterday": [], "This Week": [], "Older": []}
        for item in st.session_state.chat_sessions[:50]:
            try:
                item_date = datetime.fromisoformat(item.get("timestamp", "")).date()
            except Exception:
                item_date = today
            if item_date == today:
                groups["Today"].append(item)
            elif item_date == yesterday:
                groups["Yesterday"].append(item)
            elif item_date >= this_week_start:
                groups["This Week"].append(item)
            else:
                groups["Older"].append(item)

        for group_name, items in groups.items():
            if not items:
                continue
            st.caption(f"── {group_name} ──")
            for item in items:
                label = item.get("title", "Untitled Chat")
                label = label[:42] + ("..." if len(label) > 42 else "")
                
                # Highlight active session
                is_active = st.session_state.get("current_session_id") == item["id"]
                display_label = f"💬 {label}" if is_active else label
                
                col1, col2 = st.columns([5, 1])
                with col1:
                    if st.button(f"{display_label}", key=f"history_{item['id']}", width='stretch'):
                        raw_msgs = fetch_session_messages(item["id"])
                        normalized_msgs = []
                        for m in raw_msgs:
                            msg_data = {"role": m["role"], "content": m["content"], "display_content": m["content"]}
                            if m.get("metadata"):
                                try:
                                    meta = json.loads(m["metadata"])
                                    if isinstance(meta, dict):
                                        msg_data.update(meta)
                                except Exception:
                                    pass
                            # Clean up any legacy contaminated RAG text from display_content
                            if isinstance(msg_data.get("display_content"), str) and "User Query:" in msg_data["display_content"]:
                                msg_data["display_content"] = msg_data["display_content"].split("User Query:")[-1].strip()
                            normalized_msgs.append(msg_data)
                        st.session_state.messages = normalized_msgs
                        st.session_state.current_session_id = item["id"]
                        rerun_app()
                with col2:
                    if st.button("🗑️", key=f"del_{item['id']}"):
                        delete_chat_session(item["id"])
                        st.session_state.chat_sessions = load_chat_sessions(search=st.session_state.history_search)
                        if st.session_state.get("current_session_id") == item["id"]:
                            reset_chat()
                        rerun_app()
    else:
        st.info("No saved chats yet.")





st.markdown("<div class='app-title'>Agent Market Place</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='app-subtitle'>Evaluate, benchmark, and compare local LLMs side-by-side.</div>",
    unsafe_allow_html=True,
)

tabs = st.tabs(["💬 Chat", "🏪 Model Store", "📊 Benchmarks & History", "⚙️ Settings"])


with tabs[0]:
    top_cols = st.columns([1, 1, 1, 1])
    top_cols[0].metric("Selected models", len(st.session_state.selected_models))
    top_cols[1].metric("Available models", len(st.session_state.available_models))
    top_cols[2].metric("Mode", st.session_state.task_mode)
    top_cols[3].metric("Backend", "Ready" if health.get("ollama_connected") else "Offline")

    import re
    if st.session_state.get("custom_system_prompt"):
        var_matches = re.findall(r'\{\{([^}]+)\}\}', st.session_state.custom_system_prompt)
        if var_matches:
            with st.expander("📝 Fill Template Variables", expanded=True):
                if "template_vars" not in st.session_state:
                    st.session_state.template_vars = {}
                cols = st.columns(min(len(var_matches), 3) or 1)
                for i, v in enumerate(var_matches):
                    with cols[i % len(cols)]:
                        st.session_state.template_vars[v] = st.text_input(f"{v}", value=st.session_state.template_vars.get(v, ""), key=f"var_{v}")

    if st.session_state.task_mode == "Coding" and len(st.session_state.selected_models) > 1:
        st.warning("For coding questions, one model is usually faster and more reliable on a local CPU.")

    for msg_idx, message in enumerate(st.session_state.messages):
        avatar_map = {"user": "🧑‍💻", "assistant": "🤖", "system": "⚙️"}
        with st.chat_message(message["role"], avatar=avatar_map.get(message["role"])):
            display_text = message.get("display_content", message["content"])
            
            if message["role"] == "assistant":
                if message.get("search_sources"):
                    st.markdown("### 🌐 Web Sources")
                    cols = st.columns(len(message["search_sources"][:4]) + 1)
                    for i, source in enumerate(message["search_sources"][:4]):
                        with cols[i]:
                            st.markdown(f'''
                            <div style="border: 1px solid #e2e8f0; padding: 10px; border-radius: 8px; font-size: 12px; height: 100%;">
                                <strong>[{i+1}] {source.get("title", "Untitled")[:40]}...</strong><br/>
                                <a href="{source.get("href", "#")}" target="_blank" style="color: #4f46e5; text-decoration: none;">Read source ↗</a>
                            </div>
                            ''', unsafe_allow_html=True)
                    st.markdown("<br/>", unsafe_allow_html=True)
                
                reasoning, cleaned_text = GuardrailsPipeline.extract_reasoning_chain(display_text)
                if reasoning:
                    with st.expander("💭 Reasoning Process (<think> chain)", expanded=False):
                        st.markdown(reasoning)
                    st.markdown(cleaned_text)
                else:
                    st.markdown(display_text)
            else:
                if message.get("attachment_name"):
                    st.markdown(f"📎 **Attachment:** `{message['attachment_name']}`")
                if message.get("image_b64"):
                    st.markdown(f'<img src="data:image/jpeg;base64,{message["image_b64"]}" style="max-height: 200px; border-radius: 8px; margin-bottom: 10px;"/>', unsafe_allow_html=True)
                st.markdown(display_text)
                
                with st.popover("✏️ Edit & Branch"):
                    new_text = st.text_area("Edit your message", value=display_text, key=f"edit_{msg_idx}", height=100)
                    if st.button("Branch from here", key=f"branch_{msg_idx}"):
                        st.session_state.messages = st.session_state.messages[:msg_idx]
                        st.session_state.auto_query = new_text
                        st.session_state.current_session_id = None
                        rerun_app()
                
            if message["role"] == "assistant":
                # Check for ALL code blocks to show export option
                import re
                py_matches = re.finditer(r'```([a-zA-Z0-9_\-\+]*)\n(.*?)```', display_text, re.DOTALL)
                for block_idx, match in enumerate(py_matches):
                    code_lang = match.group(1) or "txt"
                    code_block = match.group(2)
                    with st.expander(f"💾 Save {code_lang.title() if code_lang != 'txt' else 'Code'} Block {block_idx+1} to Workspace", expanded=False):
                        col_fn, col_btn = st.columns([0.7, 0.3])
                        with col_fn:
                            ext = "py" if code_lang == "python" else "js" if code_lang in ("javascript", "js") else "html" if code_lang == "html" else "txt"
                            save_fn = st.text_input("Filename", value=f"script_{msg_idx}_{block_idx+1}.{ext}", key=f"fn_{msg_idx}_{block_idx}")
                        with col_btn:
                                if st.button("Save", key=f"btn_{msg_idx}_{block_idx}"):
                                    try:
                                        with open(save_fn, "w", encoding="utf-8") as f_save:
                                            f_save.write(code_block)
                                        st.toast(f"✅ Saved script as {save_fn}!")
                                    except Exception as e:
                                        st.error(f"Error saving: {e}")
            if message["role"] == "assistant":
                m_parts = []
                if message.get("tokens_per_sec"):
                    m_parts.append(f"⚡ {message['tokens_per_sec']} t/s")
                if message.get("latency_ms"):
                    m_parts.append(f"⏱️ {round(message['latency_ms']/1000, 2)}s")
                if message.get("model"):
                    m_parts.append(f"🤖 {format_model_name(message['model'])}")
                if "timestamp" in message:
                    m_parts.append(message["timestamp"])
                if m_parts:
                    st.markdown(f"<div style='text-align: right; font-size: 0.75em; color: #64748b; margin-top: -5px;'>{' · '.join(m_parts)}</div>", unsafe_allow_html=True)
            elif "timestamp" in message:
                st.markdown(f"<div style='text-align: right; font-size: 0.7em; color: gray; margin-top: -10px;'>{message['timestamp']}</div>", unsafe_allow_html=True)
                
            if message["role"] == "assistant" and msg_idx == len(st.session_state.messages) - 1:
                if st.button("↻ Regenerate Response", key="regen_last_inline", help="Regenerate this response"):
                    st.session_state.messages.pop()
                    st.session_state.auto_query = st.session_state.messages[-1]["content"] if st.session_state.messages else ""
                    if st.session_state.messages:
                        st.session_state.messages.pop()
                    rerun_app()
                    
            if "audio" in message and message["audio"]:
                try:
                    st.audio(message["audio"], format="audio/mp3", autoplay=True)
                except: pass
            
            # Guardrails & Output Validation Pipeline
            if message["role"] == "assistant":
                import re

                # 1. RAG Faithfulness / Grounding Check
                if st.session_state.get("retrieved_rag_context"):
                    g_score = GuardrailsPipeline.evaluate_grounding(st.session_state.retrieved_rag_context, message["content"])
                    st.caption(f"🛡️ **Guardrails Grounding Score**: `{g_score}%` (Grounded in uploaded document)")

                # 2. Live Artifact Preview (HTML/SVG) — Open in Panel
                html_matches = re.findall(r"```(?:html|svg)\n(.*?)```", message["content"], re.DOTALL)
                for h_idx, snippet in enumerate(html_matches):
                    art_key = f"art_html_{hash(display_text)}_{h_idx}"
                    if st.button("🎨 Open HTML Artifact in Panel", key=art_key):
                        st.session_state.active_artifact = {
                            "type": "html",
                            "content": snippet,
                            "title": "HTML / SVG Artifact"
                        }
                        rerun_app()

                # 3. Code Syntax AST Guardrail — Open in Panel
                py_matches = re.findall(r"```python\n(.*?)```", message["content"], re.DOTALL)
                for py_idx, snippet in enumerate(py_matches):
                    is_valid, err_msg, lineno = GuardrailsPipeline.validate_python_syntax(snippet)
                    syntax_icon = "✅" if is_valid else f"⚠️ Line {lineno}"
                    btn_cols = st.columns([2, 2, 5])
                    with btn_cols[0]:
                        art_key = f"art_py_{hash(display_text)}_{py_idx}"
                        if st.button(f"🐍 Open in Panel", key=art_key):
                            st.session_state.active_artifact = {
                                "type": "code",
                                "language": "python",
                                "content": snippet,
                                "title": "Python Script"
                            }
                            rerun_app()
                    with btn_cols[1]:
                        run_key = f"run_py_{hash(display_text)}_{py_idx}"
                        if st.button("▶️ Run", key=run_key):
                            import subprocess, tempfile
                            with st.spinner("Executing..."):
                                try:
                                    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                                        f.write(snippet)
                                        tmp_path = f.name
                                    res = subprocess.run(["python", tmp_path], capture_output=True, text=True, timeout=10)
                                    if res.returncode == 0:
                                        st.success("Execution Successful")
                                        st.code(res.stdout or "(No console output)")
                                    else:
                                        st.error("Execution Failed")
                                        st.code(res.stderr)
                                except Exception as e:
                                    st.error(f"Error running code: {e}")
                    with btn_cols[2]:
                        st.caption(f"Syntax: {syntax_icon}")

                # 4. JSON Repair and Dashboard Rendering
                json_matches = re.findall(r"```json\n(.*?)```", message["content"], re.DOTALL)
                for j_idx, json_snippet in enumerate(json_matches):
                    obj, was_repaired = GuardrailsPipeline.repair_json(json_snippet)
                    if was_repaired:
                        st.info("🛡️ **Guardrails Auto-Repair**: Fixed malformed JSON")
                    
                    if obj and isinstance(obj, dict) and "chart_type" in obj and "data" in obj:
                        chart_type = obj["chart_type"]
                        data = obj["data"]
                        try:
                            import pandas as pd
                            df = pd.DataFrame(data)
                            if "x" in df.columns:
                                df.set_index("x", inplace=True)
                            st.caption(f"📊 **Auto-Dashboard**: {chart_type.title()} Chart")
                            if chart_type == "bar":
                                st.bar_chart(df)
                            elif chart_type == "line":
                                st.line_chart(df)
                            elif chart_type == "scatter":
                                st.scatter_chart(df)
                            else:
                                st.line_chart(df)
                        except Exception as e:
                            st.error(f"Failed to render chart: {e}")

                    elif obj and isinstance(obj, dict) and "graph" in obj:
                        graph_data = obj["graph"]
                        try:
                            from pyvis.network import Network
                            import tempfile
                            net = Network(height="400px", width="100%", bgcolor="#222222", font_color="white", directed=True)
                            net.barnes_hut()
                            for edge in graph_data:
                                source = edge.get("source", "Unknown")
                                target = edge.get("target", "Unknown")
                                relation = edge.get("relation", "")
                                net.add_node(source, label=source, title=source, color="#1f78b4")
                                net.add_node(target, label=target, title=target, color="#33a02c")
                                net.add_edge(source, target, title=relation, label=relation)
                            html_string = net.generate_html()
                            art_key = f"art_graph_{hash(display_text)}_{j_idx}"
                            if st.button("🕸️ Open Knowledge Graph in Panel", key=art_key):
                                st.session_state.active_artifact = {
                                    "type": "html",
                                    "content": html_string,
                                    "title": "Knowledge Graph"
                                }
                                rerun_app()
                        except Exception as e:
                            st.error(f"Failed to build knowledge graph: {e}")

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="empty-panel">
            Start chatting below. Try: <em>"Explain how TCP/IP works"</em>, 
            <em>"Write a Python function to parse JSON"</em>, or any question you have.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        pass

    uploaded_file = None
    crawl_url = ""
    audio_val = None
    
    st.markdown("<div style='margin-bottom: 10px;'></div>", unsafe_allow_html=True)
    
    # Inline Attachment & Settings Toolbar
    toolbar_cols = st.columns([1.0, 1.3, 1.0, 1.2, 1.5, 1.5, 1.5, 2.0, 2.5])
    
    with toolbar_cols[0]:
        with st.popover("📎", help="Attach"):
            uploaded_file = st.file_uploader("Upload document or image (PDF, TXT, MD, PNG, JPG)", type=["pdf", "txt", "md", "png", "jpg", "jpeg"], key="main_file_uploader")
            
    with toolbar_cols[1]:
        with st.popover("📂", help="Workspace"):
            st.caption("Index full local folders into RAG")
            workspace_dir = st.text_input("Folder Path:", placeholder="C:/Projects/MyApp")
            if st.button("Index Now", use_container_width=True) and workspace_dir:
                with st.spinner("Indexing workspace..."):
                    from rag import index_workspace
                    res = index_workspace(workspace_dir)
                    if res.get("status") == "success":
                        st.toast(res["message"])
                    else:
                        st.error(res["message"])
    
    with toolbar_cols[2]:
        with st.popover("🌐", help="Crawl"):
            crawl_url = st.text_input("Website URL to crawl:", placeholder="https://example.com")
            
    with toolbar_cols[3]:
        if hasattr(st, "audio_input"):
            with st.popover("🎙️", help="Voice"):
                audio_val = st.audio_input("Record voice message:")

    with toolbar_cols[4]:
        with st.popover("🎭", help="Persona"):
            st.caption("Quick Persona Switch")
            p_opts = list(st.session_state.get("personas", {}).keys())
            if p_opts:
                sel_p = st.selectbox("Persona", p_opts, label_visibility="collapsed")
                if st.button("Apply", key="btn_quick_persona", use_container_width=True):
                    p_data = st.session_state.personas[sel_p]
                    if p_data.get("model") in st.session_state.available_models:
                        st.session_state.selected_models = [p_data["model"]]
                    st.session_state.custom_system_prompt = p_data.get("prompt", "")
                    st.session_state.temperature = p_data.get("temperature", 0.7)
                    st.session_state.max_tokens = p_data.get("max_tokens", 1024)
                    st.toast(f"Applied: {sel_p}")
                    rerun_app()
            else:
                st.caption("No personas available.")

    with toolbar_cols[5]:
        with st.popover("📥", help="Export"):
            st.caption("Download Active Chat")
            chat_md = "\n\n".join([f"**{m['role'].capitalize()}**:\n{m.get('content', '')}" for m in st.session_state.messages])
            st.download_button("⬇️ Markdown (.md)", data=chat_md, file_name="chat_export.md", mime="text/markdown", use_container_width=True)
            chat_txt = "\n\n".join([f"{m['role'].capitalize()}: {m.get('content', '')}" for m in st.session_state.messages])
            st.download_button("⬇️ Plain Text (.txt)", data=chat_txt, file_name="chat_export.txt", mime="text/plain", use_container_width=True)

    with toolbar_cols[6]:
        with st.popover("🕰️", help="History"):
            st.caption("Past Chat Sessions")
            sessions = st.session_state.get("chat_sessions", [])
            if not sessions:
                sessions = load_chat_sessions()
                st.session_state.chat_sessions = sessions
                
            if sessions:
                for sess in sessions[:15]:
                    if st.button(f"📄 {sess.get('title', 'Chat')[:25]}", key=f"load_sess_{sess['id']}", use_container_width=True):
                        st.session_state.current_session_id = sess["id"]
                        st.session_state.messages = fetch_session_messages(sess["id"])
                        st.toast(f"Loaded: {sess.get('title', 'Chat')[:20]}")
                        rerun_app()
            else:
                st.caption("No history yet.")

    with toolbar_cols[7]:
        st.session_state.task_mode = st.selectbox(
            "Task mode for next message",
            TASK_MODES,
            index=TASK_MODES.index(st.session_state.task_mode) if st.session_state.task_mode in TASK_MODES else 0,
            label_visibility="collapsed"
        )
        
    with toolbar_cols[8]:
        # Context window warning
        total_tokens = sum(len(str(m.get("content", ""))) // 4 for m in st.session_state.messages)
        if total_tokens > 4000:
            st.warning("⚠️ Context window is long.")
    
    # ─── Artifact Panel Renderer ───────────────────────────────────────────────
    if st.session_state.active_artifact:
        artifact = st.session_state.active_artifact
        art_type = artifact.get("type", "code")
        art_title = artifact.get("title", "Artifact")
        art_content = artifact.get("content", "")
        art_lang = artifact.get("language", "text")

        st.markdown("<hr style='margin: 10px 0; border-color: #334155;'>", unsafe_allow_html=True)
        
        # Header with Title and Close Button
        header_cols = st.columns([0.85, 0.15])
        with header_cols[0]:
            st.markdown(f"### ⚡ {art_title}")
        with header_cols[1]:
            if st.button("✕ Close", key="close_artifact_panel", use_container_width=True):
                st.session_state.active_artifact = None
                rerun_app()

        # Render Content
        if art_type == "html":
            st.components.v1.html(art_content, height=600, scrolling=True)
        else:
            # st.code handles triple backticks and has a native copy button!
            st.code(art_content, language=art_lang)


    # Render suggested follow-up questions
    if st.session_state.get("follow_ups"):
        st.markdown("<p style='font-size: 13px; color: #64748b; margin-bottom: 4px; margin-top: 10px;'>🔍 <strong>Suggested Follow-ups:</strong></p>", unsafe_allow_html=True)
        cols = st.columns(len(st.session_state.follow_ups))
        for idx, q_text in enumerate(st.session_state.follow_ups):
            with cols[idx]:
                if st.button(q_text, key=f"follow_up_q_{idx}", use_container_width=True):
                    st.session_state.regenerate_prompt = q_text
                    st.session_state.follow_ups = []
                    rerun_app()

    status_bar_placeholder = st.empty()
    stop_btn_placeholder = st.empty()
    
    # Auto-Scroll Injector
    st.components.v1.html("""
        <script>
            const scrollToBottom = () => {
                window.parent.scrollTo({top: window.parent.document.body.scrollHeight, behavior: 'smooth'});
            };
            const observer = new MutationObserver(scrollToBottom);
            observer.observe(window.parent.document.body, { childList: true, subtree: true });
        </script>
    """, height=0)
    
    # Render Context Chips
    chips = []
    if uploaded_file: chips.append(f"📎 **{uploaded_file.name}**")
    if crawl_url: chips.append(f"🌐 **{crawl_url[:30]}...**")
    if audio_val: chips.append(f"🎙️ **Audio Queued**")
    if chips:
        status_bar_placeholder.markdown(f"<div style='background-color: #f1f5f9; padding: 5px 12px; border-radius: 12px; display: inline-block; font-size: 0.85em; color: #475569; margin-bottom: 5px;'>{' &nbsp;|&nbsp; '.join(chips)}</div>", unsafe_allow_html=True)

    prompt = st.chat_input("Ask a question, request code, or compare model behavior")
    if st.session_state.get("auto_query"):
        prompt = st.session_state.auto_query
        st.session_state.auto_query = None
    
    # Audio transcription: only run ONCE per new recording (deduplicated by size+content hash)
    if audio_val is not None:
        import hashlib
        audio_bytes = audio_val.getvalue()
        audio_hash = hashlib.md5(audio_bytes).hexdigest()
        if st.session_state.get("last_audio_hash") != audio_hash:
            st.session_state.last_audio_hash = audio_hash
            import speech_recognition as sr
            with st.spinner("Transcribing audio..."):
                try:
                    r = sr.Recognizer()
                    with sr.AudioFile(audio_val) as source:
                        audio_data = r.record(source)
                        transcribed = r.recognize_google(audio_data)
                        st.session_state["pending_voice_prompt"] = transcribed
                        st.info(f"🎙️ You said: *{transcribed}* — hit Enter or it will be auto-submitted.")
                except Exception as e:
                    st.error(f"Transcription error: {e}")

    # Use voice prompt if no text typed
    if not prompt and st.session_state.get("pending_voice_prompt"):
        prompt = st.session_state.pop("pending_voice_prompt")
                
    if st.session_state.get("regenerate_prompt"):
        prompt = st.session_state.regenerate_prompt
        del st.session_state.regenerate_prompt
        

    if prompt:

        if not st.session_state.selected_models:
            st.warning("Select at least one model in the sidebar.")
            st.stop()
        if not health.get("ollama_connected") and not st.session_state.get("use_cloud", False):
            st.warning("Backend or Ollama is not ready. Start Ollama or enable Cloud Mode in Settings.")
            st.stop()

        # Apply PII Guardrail Redaction
        clean_prompt = GuardrailsPipeline.redact_pii(prompt)
        
        # Check for Context Window Compression
        total_tokens = sum(len(str(m.get("content", ""))) // 4 for m in st.session_state.messages)
        if total_tokens > 4000:
            st.toast("⚡ Auto-compressing older context window to maintain speed...")

        # Prepare attachment metadata for DB
        image_b64 = None
        attachment_name = None
        file_content = ""
        
        if uploaded_file is not None:
            attachment_name = uploaded_file.name
            if uploaded_file.name.lower().endswith((".png", ".jpg", ".jpeg")):
                import base64
                image_b64 = base64.b64encode(uploaded_file.getvalue()).decode("utf-8")
            elif uploaded_file.name.lower().endswith(".pdf"):
                try:
                    import pypdf
                    pdf_reader = pypdf.PdfReader(uploaded_file)
                    file_content = "\n".join([page.extract_text() or "" for page in pdf_reader.pages])
                except Exception as e:
                    st.error(f"Error reading PDF: {e}")
            else:
                file_content = uploaded_file.getvalue().decode("utf-8")
                
        if crawl_url:
            with st.spinner("Deep Crawling Website..."):
                try:
                    import tools
                    crawled_content = tools.crawl_website(crawl_url, max_pages=5)
                    file_content += "\n" + crawled_content
                    attachment_name = crawl_url
                    st.success(f"Crawled successfully! Extracted {len(crawled_content)} characters.")
                except Exception as e:
                    st.error(f"Error crawling website: {e}")

        # Smart Context Bypass / RAG
        final_prompt_content = clean_prompt
        
        def prune_python_code(code_str: str) -> str:
            if not st.session_state.get("prune_context"):
                return code_str
            import re
            code = re.sub(r'\"\"\"[\s\S]*?\"\"\"', '', code_str)
            code = re.sub(r'\'\'\'[\s\S]*?\'\'\'', '', code)
            code = re.sub(r'#.*', '', code)
            return '\n'.join([line for line in code.split('\n') if line.strip()])

        # --- Claude-Style Workspace Context ---
        active_ws = st.session_state.get("active_workspace", "Default")
        ws_data = st.session_state.workspaces.get(active_ws, {})
        if ws_data:
            sys_prompt = ws_data.get("system_prompt", "")
            if sys_prompt:
                final_prompt_content = f"[Workspace Instructions]\n{sys_prompt}\n\n" + final_prompt_content
            
            if st.session_state.get("pin_git_diff"):
                try:
                    import subprocess
                    diff_out = subprocess.check_output(["git", "diff"], text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
                    if diff_out:
                        file_content += f"\n--- Git Diff ---\n{diff_out}\n"
                except Exception:
                    pass
            
            import os
            for p in ws_data.get("pinned_files", []):
                try:
                    if os.path.isfile(p):
                        if p.lower().endswith((".png", ".jpg", ".jpeg")):
                            continue
                        elif p.lower().endswith(".pdf"):
                            try:
                                import pypdf
                                pdf_reader = pypdf.PdfReader(p)
                                text = "\n".join([page.extract_text() or "" for page in pdf_reader.pages])
                                file_content += f"\n--- Workspace File: {p} ---\n" + text
                            except ImportError:
                                st.toast("⚠️ Install 'pypdf' to parse PDFs.", icon="📦")
                        else:
                            with open(p, "r", encoding="utf-8", errors="replace") as f:
                                txt = f.read()
                                if p.endswith(".py"): txt = prune_python_code(txt)
                                file_content += f"\n--- Workspace File: {p} ---\n" + txt
                except Exception as e:
                    st.toast(f"⚠️ Error reading workspace file {p}: {e}")
        
        
        # --- Cursor-Style @ Mentions ---
        import re
        import os
        
        # 1. Parse @file:path
        file_mentions = re.findall(r'@file:([^\s]+)', final_prompt_content)
        for filepath in file_mentions:
            try:
                if os.path.isfile(filepath):
                    if filepath.lower().endswith((".png", ".jpg", ".jpeg")):
                        continue
                    elif filepath.lower().endswith(".pdf"):
                        try:
                            import pypdf
                            pdf_reader = pypdf.PdfReader(filepath)
                            text = "\n".join([page.extract_text() or "" for page in pdf_reader.pages])
                            file_content += f"\n--- {filepath} ---\n" + text
                        except ImportError:
                            st.toast("⚠️ Install 'pypdf' to parse PDFs.", icon="📦")
                    else:
                        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                            txt = f.read()
                            if filepath.endswith(".py"): txt = prune_python_code(txt)
                            file_content += f"\n--- {filepath} ---\n" + txt
                else:
                    st.toast(f"⚠️ Could not find file: {filepath}")
            except Exception as e:
                st.toast(f"⚠️ Error reading {filepath}: {e}")
                
        # 2. Parse @url:link
        url_mentions = re.findall(r'@url:([^\s]+)', final_prompt_content)
        if url_mentions:
            import tools
            with st.spinner("Fetching URL mentions..."):
                for url in url_mentions:
                    try:
                        crawled_url = tools.crawl_website(url, max_pages=1)
                        file_content += f"\n--- {url} ---\n" + crawled_url
                    except Exception as e:
                        st.toast(f"⚠️ Error fetching {url}: {e}")

        # --- Perplexity-Style Web Search ---
        search_sources = []
        if st.session_state.get("use_web_search", False):
            import tools
            with st.spinner("🌐 Searching the web..."):
                search_results_raw = tools.web_search_raw(clean_prompt, max_results=5)
                if search_results_raw:
                    search_sources = search_results_raw
                    formatted = []
                    for idx, r in enumerate(search_results_raw, 1):
                        title = r.get("title", "Untitled")
                        url = r.get("href", "#")
                        body = r.get("body", "")
                        formatted.append(f"[{idx}] {title}\nURL: {url}\nSummary: {body}\n")
                    file_content += "\n--- Web Search Results ---\n" + "\n".join(formatted)
        
        # Disable automatic unrequested workspace retrieval on every simple prompt
        pass
        
        if file_content:
            if len(file_content) < 30000:
                # Small file bypass
                final_prompt_content = f"[ATTACHED CONTEXT]\n{file_content}\n\nUser Query: {clean_prompt}"
            else:
                if len(file_content) > 100000:
                    st.warning(f"⚠️ Document is very large ({len(file_content)} characters). Extracting only the most relevant parts to prevent crashing.")
                rag = SimpleRAG()
                retrieved_context = rag.retrieve(
                    file_content, 
                    clean_prompt, 
                    top_k=4, 
                    embed_model=st.session_state.get("embedding_model", "nomic-embed-text"),
                    threshold=st.session_state.get("rag_threshold", 0.0)
                )
                st.session_state.retrieved_rag_context = retrieved_context
                final_prompt_content = f"{retrieved_context}\n\nUser Query: {clean_prompt}"
                
                with st.expander("📚 Retrieved Chunks", expanded=False):
                    if retrieved_context:
                        st.markdown(retrieved_context)
                    else:
                        st.markdown("*(No chunks matched threshold)*")

        if not st.session_state.get("current_session_id"):
            words = prompt.split()
            title = " ".join(words[:6]).capitalize() + ("..." if len(words) > 6 else "")
            session_id = create_session(title)
            st.session_state.current_session_id = session_id
            st.session_state.chat_sessions = load_chat_sessions()

        msg_metadata = {"display_content": prompt}
        if attachment_name:
            msg_metadata["attachment_name"] = attachment_name
        if image_b64:
            msg_metadata["image_b64"] = image_b64
            
        if st.session_state.get("current_session_id"):
            save_message(st.session_state.current_session_id, "user", final_prompt_content, metadata=msg_metadata if msg_metadata else None)

        import datetime
        timestamp_str = datetime.datetime.now().strftime("%I:%M %p")
        msg_data = {"role": "user", "content": final_prompt_content, "display_content": prompt, "timestamp": timestamp_str}
        if msg_metadata:
            msg_data.update(msg_metadata)
            
        st.session_state.messages.append(msg_data)
        st.session_state.last_query = final_prompt_content
        
        with st.chat_message("user"):
            if attachment_name:
                st.markdown(f"📎 **Attachment:** `{attachment_name}`")
            if image_b64:
                st.markdown(f'<img src="data:image/jpeg;base64,{image_b64}" style="max-height: 200px; border-radius: 8px; margin-bottom: 10px;"/>', unsafe_allow_html=True)
            st.markdown(prompt)
            
        if "auto" in st.session_state.selected_models:
            with st.spinner("Auto-Pilot routing..."):
                if image_b64:
                    installed = st.session_state.available_models
                    vision_models = [m for m in installed if "llava" in m.lower() or "vision" in m.lower()]
                    real_model = vision_models[0] if vision_models else installed[0]
                else:
                    real_model = get_routing(prompt, st.session_state.task_mode)
                models_for_request = [real_model]
        else:
            models_for_request = st.session_state.selected_models
            
        # 3. Smart Context Compression & 4. Intelligent VRAM Governor
        try:
            import requests
            requests.post(f"{API_URL}/hardware/unload", timeout=2) # Flush VRAM safely before heavy generation
        except:
            pass
            
        context_msgs = []
        if len(st.session_state.messages) > 12:
            old_text = "\n".join([f"{m['role']}: {m.get('content', '')[:200]}" for m in st.session_state.messages[:-12]])
            context_msgs.append({"role": "system", "content": f"[COMPRESSED HISTORY SUMMARY]: {old_text}"})
            context_msgs.extend(st.session_state.messages[-12:])
        else:
            context_msgs = st.session_state.messages

        final_sys_prompt = st.session_state.custom_system_prompt if st.session_state.custom_system_prompt.strip() else None
        if final_sys_prompt and st.session_state.get("template_vars"):
            for k, v in st.session_state.template_vars.items():
                if v:
                    final_sys_prompt = final_sys_prompt.replace(f"{{{{{k}}}}}", v)

        payload = {
            "query_text": final_prompt_content,
            "models": models_for_request,
            "task_mode": st.session_state.task_mode,
            "per_model_timeout": st.session_state.per_model_timeout,
            "messages": st.session_state.messages[-10:],
            "temperature": st.session_state.temperature,
            "max_tokens": st.session_state.max_tokens,
            "custom_system_prompt": final_sys_prompt,
            "use_web_search": st.session_state.get("use_web_search", False),
            "model_params": st.session_state.get("model_params") if st.session_state.get("customize_per_model") else None,
            "use_cloud": st.session_state.get("use_cloud", False),
            "cloud_provider": st.session_state.get("cloud_provider", "Groq"),
            "cloud_base_url": st.session_state.get("cloud_base_url", "https://api.groq.com/openai/v1"),
            "cloud_api_key": st.session_state.get("cloud_api_key", ""),
        }
        if image_b64:
            payload["images"] = [image_b64]

        def stream_with_thought_parsing(stream, container):
            is_thinking = False
            accumulated_think = ""
            accumulated_main = ""
            
            with container:
                think_placeholder = st.empty()
                main_placeholder = st.empty()
                perf_placeholder = st.empty()
            
            buffer = ""
            think_content_box = None
            
            st.session_state.generation_in_progress = True
            st.session_state.partial_text = ""
            
            import time
            start_t = time.time()
            token_count = 0
            
            try:
                for chunk in stream:
                    buffer += chunk
                    # Approximate token count by word splitting
                    token_count += len(chunk.replace(" ", "  ").split())
                    
                    elapsed = time.time() - start_t
                    if elapsed > 0.5:
                        tps = token_count / elapsed
                        perf_placeholder.markdown(f"<div style='text-align: right; font-size: 0.8em; color: gray;'>⚡ {tps:.1f} tok/s</div>", unsafe_allow_html=True)

                    while True:
                        if not is_thinking:
                            if "<think>" in buffer:
                                parts = buffer.split("<think>", 1)
                                accumulated_main += parts[0]
                                st.session_state.partial_text = accumulated_main
                                if accumulated_main:
                                    main_placeholder.markdown(accumulated_main + "▌")
                                is_thinking = True
                                buffer = parts[1]
                                with think_placeholder.container():
                                    think_status = st.status("🧠 Thinking...", expanded=True)
                                    think_content_box = think_status.empty()
                            else:
                                if len(buffer) > 7:
                                    safe_part = buffer[:-7]
                                    buffer = buffer[-7:]
                                    accumulated_main += safe_part
                                    st.session_state.partial_text = accumulated_main
                                    if accumulated_main:
                                        main_placeholder.markdown(accumulated_main + "▌")
                                break
                        else:
                            if "</think>" in buffer:
                                parts = buffer.split("</think>", 1)
                                accumulated_think += parts[0]
                                if think_content_box is not None:
                                    think_content_box.markdown(accumulated_think)
                                is_thinking = False
                                buffer = parts[1]
                                think_placeholder.empty()
                                with think_placeholder.container():
                                    with st.expander("🧠 Thought Process", expanded=False):
                                        st.markdown(accumulated_think)
                            else:
                                if len(buffer) > 8:
                                    safe_part = buffer[:-8]
                                    buffer = buffer[-8:]
                                    accumulated_think += safe_part
                                    if think_content_box is not None:
                                        think_content_box.markdown(accumulated_think + "▌")
                                break
                                
                if buffer:
                    if is_thinking:
                        accumulated_think += buffer
                        if think_content_box is not None:
                            think_content_box.markdown(accumulated_think)
                    else:
                        accumulated_main += buffer
                        st.session_state.partial_text = accumulated_main
                        
                import re
                accumulated_main = re.sub(r'\[MEMORY:.*?\]', '', accumulated_main).strip()
                main_placeholder.markdown(accumulated_main)
                # Show final performance counter
                elapsed = time.time() - start_t
                if elapsed > 0:
                    tps = token_count / elapsed
                    used_model = format_model_name(models_for_request[0]) if models_for_request else "Default"
                    used_backend = f"Cloud ({st.session_state.get('cloud_provider', 'Groq')})" if st.session_state.get("use_cloud") else "Local Ollama"
                    perf_placeholder.markdown(f"<div style='text-align: right; font-size: 0.8em; color: gray;'>⚡ Finished in {elapsed:.1f}s ({tps:.1f} tok/s) • <b>{used_model}</b> via {used_backend}</div>", unsafe_allow_html=True)
                else:
                    perf_placeholder.empty()
            finally:
                st.session_state.generation_in_progress = False
                st.session_state.partial_text = ""
            
            return accumulated_main

        if len(models_for_request) == 1:
            with st.chat_message("assistant", avatar="🤖"):
                try:
                    # Render Stop Generating button centered
                    with stop_btn_placeholder.container():
                        if st.button("⏹️ Stop Generating", key="stop_gen_btn", use_container_width=True):
                            st.session_state.generation_in_progress = False
                            st.stop()
                        
                    if search_sources:
                        st.markdown("### 🌐 Web Sources")
                        cols = st.columns(len(search_sources[:4]) + 1)
                        for i, source in enumerate(search_sources[:4]):
                            with cols[i]:
                                st.markdown(f'''
                                <div style="border: 1px solid #e2e8f0; padding: 10px; border-radius: 8px; font-size: 12px; height: 100%;">
                                    <strong>[{i+1}] {source.get("title", "Untitled")[:40]}...</strong><br/>
                                    <a href="{source.get("href", "#")}" target="_blank" style="color: #4f46e5; text-decoration: none;">Read source ↗</a>
                                </div>
                                ''', unsafe_allow_html=True)
                        st.markdown("<br/>", unsafe_allow_html=True)

                    placeholder = st.empty()
                    with placeholder.container():
                        st.markdown("⏳ *Thinking...*")
                    
                    import time
                    t_start = time.time()
                    try:
                        response_stream = stream_query(payload, timeout=st.session_state.per_model_timeout + 15)
                        final_text = stream_with_thought_parsing(response_stream, placeholder)
                    except Exception as stream_err:
                        # Graceful recovery if stream crashes midway
                        placeholder.empty()
                        stop_btn_placeholder.empty()
                        st.error(f"⚠️ The model stream was interrupted: {stream_err}")
                        final_text = "*(Generation interrupted due to an error)*"
                    t_end = time.time()
                    stop_btn_placeholder.empty()
                    dur_sec = max(t_end - t_start, 0.01)
                    words_cnt = len(final_text.split())
                    tps = round((words_cnt * 1.3) / dur_sec, 1)
                    
                    import re
                    code_to_run = None
                    py_match = re.search(r'```python\n(.*?)```', final_text, re.DOTALL)
                    if py_match:
                        code_to_run = py_match.group(1)
                        st.download_button(
                            label="💾 Save code directly to workspace",
                            data=code_to_run,
                            file_name="script.py",
                            mime="text/x-python",
                            key=f"save_script_{hash(final_text)}"
                        )
                        
                    if st.session_state.get("use_data_analyst"):
                        import tools
                        import copy
                        
                        if code_to_run:
                            max_retries = 3
                            for attempt in range(max_retries):
                                st.markdown(f"🐍 *Executing Python code (Attempt {attempt + 1}/{max_retries})...*")
                                res = tools.CodeSandbox.execute_python_code(code_to_run)
                                output = res["output"] or ""
                                error = res["error"] or ""
                                
                                run_result = f"""

**Auto-Execution Result:**
```text
{output}
```"""
                                if error:
                                    run_result += f"""
**Error:**
```text
{error}
```"""
                                st.markdown(run_result)
                                
                                if not error:
                                    break
                                    
                                # Request correction
                                st.markdown(f"⚠️ *Code failed with error. Attempting self-correction {attempt + 1}/{max_retries}...*")
                                correction_prompt = (
                                    f"The Python code failed with this error:\n```\n{error}\n```\n"
                                    f"Please fix the code and output the full corrected code inside a ` ```python ` block."
                                )
                                corr_payload = copy.deepcopy(payload)
                                corr_payload["query_text"] = correction_prompt
                                corr_payload["messages"] = st.session_state.messages + [{"role": "assistant", "content": final_text}]
                                
                                try:
                                    placeholder = st.empty()
                                    response_stream = stream_query(corr_payload, timeout=st.session_state.per_model_timeout + 15)
                                    final_text = stream_with_thought_parsing(response_stream, placeholder)
                                    
                                    py_match = re.search(r'```python\n(.*?)```', final_text, re.DOTALL)
                                    if py_match:
                                        code_to_run = py_match.group(1)
                                    else:
                                        st.warning("Model did not provide a new code block for correction.")
                                        break
                                except Exception as e:
                                    st.error(f"Correction query failed: {e}")
                                    break
                            else:
                                st.error("❌ Model failed to self-correct after max retries.")
                        
                    st.session_state.best_model = models_for_request[0]
                    st.session_state.best_response = final_text
                    st.session_state.latest_results = []
                    st.session_state.blind_vote_cast = True
                    
                    import datetime
                    timestamp_str = datetime.datetime.now().strftime("%I:%M %p")
                    msg_obj = {"role": "assistant", "content": final_text, "timestamp": timestamp_str}
                    
                    if st.session_state.get("use_voice_output"):
                        try:
                            from gtts import gTTS
                            import tempfile
                            # Remove markdown/json blocks for clean speech
                            import re
                            clean_text = re.sub(r'```.*?```', 'code block omitted', final_text, flags=re.DOTALL)
                            clean_text = re.sub(r'\[.*?\]', '', clean_text)
                            
                            tts = gTTS(text=clean_text, lang='en')
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                                tts.save(fp.name)
                                msg_obj["audio"] = fp.name
                        except Exception as e:
                            st.error(f"TTS Error: {e}")
                            
                    if search_sources:
                        msg_obj["search_sources"] = search_sources
                        
                    if st.session_state.get("current_session_id"):
                        save_message(st.session_state.current_session_id, "assistant", final_text, metadata={"search_sources": search_sources} if search_sources else None)
                    st.session_state.messages.append(msg_obj)
                    st.session_state.chat_sessions = load_chat_sessions()
                    
                    # Generate follow-up questions
                    try:
                        from agents import generate_followups
                        st.session_state.follow_ups = generate_followups(st.session_state.messages)
                    except Exception as e:
                        st.session_state.follow_ups = []
                        
                    rerun_app()
                except requests.exceptions.HTTPError as error:
                    placeholder.empty()
                    detail = error.response.text
                    try:
                        detail = error.response.json().get("detail", detail)
                    except Exception:
                        pass
                    st.error(f"⚠️ Model returned an error: {detail}. Try adjusting the prompt or model settings.")
                except requests.exceptions.Timeout:
                    placeholder.empty()
                    st.error(f"⏳ The model took too long to respond (timeout: {st.session_state.per_model_timeout}s).")
                except Exception as error:
                    placeholder.empty()
                    st.error(f"⚠️ Unexpected error: {error}")
        elif st.session_state.get("use_agent_chaining"):
            with st.chat_message("assistant"):
                st.markdown("### 🔗 Multi-Agent Pipeline")
                
                # Render a Mermaid pipeline execution graph
                graph_def = "graph LR\n"
                for idx, model in enumerate(models_for_request):
                    m_label = format_model_name(model).replace(' ', '_').replace(':', '_')
                    if idx == 0:
                        graph_def += f"    Input --> {idx}_{m_label}({format_model_name(model)})\n"
                    else:
                        prev_m = models_for_request[idx-1]
                        prev_label = format_model_name(prev_m).replace(' ', '_').replace(':', '_')
                        graph_def += f"    {idx-1}_{prev_label} --> {idx}_{m_label}({format_model_name(model)})\n"
                graph_def += f"    {len(models_for_request)-1}_{format_model_name(models_for_request[-1]).replace(' ', '_').replace(':', '_')} --> Output\n"
                
                with st.expander("🔗 Pipeline execution graph", expanded=True):
                    st.markdown(f"```mermaid\n{graph_def}```")
                
                current_input = final_prompt_content
                pipeline_final = ""
                
                for step_idx, model in enumerate(models_for_request):
                    st.markdown(f"**Step {step_idx + 1}:** `{format_model_name(model)}`")
                    
                    step_prompt = (
                        f"Step {step_idx + 1} of Pipeline.\n"
                        f"Previous Stage Output:\n{current_input}\n\n"
                        f"Your task: Refine, improve, or build upon the output above according to the user's initial goal: {final_prompt_content}"
                    ) if step_idx > 0 else current_input
                    
                    import copy
                    step_payload = copy.deepcopy(payload)
                    step_payload["query_text"] = step_prompt
                    step_payload["models"] = [model]
                    
                    placeholder = st.empty()
                    with placeholder.container():
                        st.markdown("⏳ *Thinking...*")
                    
                    try:
                        response_stream = stream_query(step_payload, timeout=st.session_state.per_model_timeout + 15)
                        step_output = stream_with_thought_parsing(response_stream, placeholder)
                        current_input = step_output
                        pipeline_final = step_output
                        
                        st.markdown("---")
                    except Exception as e:
                        st.error(f"Pipeline failed at {model}: {e}")
                        break
                        
                import datetime
                timestamp_str = datetime.datetime.now().strftime("%I:%M %p")
                
                import re
                py_match = re.search(r'```python\n(.*?)```', pipeline_final, re.DOTALL)
                if py_match:
                    st.download_button(
                        label="💾 Save code directly to workspace",
                        data=py_match.group(1),
                        file_name="script.py",
                        mime="text/x-python",
                        key=f"save_script_pipe_{hash(pipeline_final)}"
                    )
                
                # Prepend the pipeline steps context for chat history readability
                history_text = f"**🔗 Multi-Agent Pipeline ({len(models_for_request)} steps):**\n\n{pipeline_final}"
                msg_obj = {"role": "assistant", "content": history_text, "timestamp": timestamp_str}
                
                if st.session_state.get("current_session_id"):
                    save_message(st.session_state.current_session_id, "assistant", history_text)
                st.session_state.messages.append(msg_obj)
                st.session_state.chat_sessions = load_chat_sessions()
                
                rerun_app()
        else:
            with st.status("Running benchmark...") as status:
                try:
                    result = None
                    for event in stream_benchmark(
                        payload,
                        timeout=max(
                            120,
                            st.session_state.per_model_timeout * len(st.session_state.selected_models) + 45,
                        ),
                    ):
                        if event["status"] == "started":
                            status.update(label=f"Started benchmarking {event['total']} models...", state="running")
                        elif event["status"] == "model_done":
                            status.write(f"{'✅' if event['success'] else '❌'} Model finished generating: {event['model']}")
                        elif event["status"] == "model_graded":
                            status.write(f"⚖️ Model graded: {event['model']}")
                        elif event["status"] == "error":
                            st.error(f"⚠️ Error: {event['detail']}")
                            break
                        elif event["status"] == "complete":
                            result = event["result"]
                            status.update(label="Benchmark complete!", state="complete")
                            break
                    
                    if result:
                        st.session_state.best_model = result.get("best_model", "")
                        st.session_state.best_response = result.get("best_response", "")
                        st.session_state.latest_results = sorted(
                            result.get("all_results", []),
                            key=lambda item: item.get("score", 0),
                            reverse=True,
                        )
                        st.session_state.blind_vote_cast = False
                        st.session_state.messages.append(
                            {"role": "assistant", "content": st.session_state.best_response}
                        )
                        st.session_state.history_items = load_history()
                        st.session_state.stats_info = load_stats()
                        rerun_app()
                except requests.exceptions.HTTPError as error:
                    detail = error.response.text
                    try:
                        detail = error.response.json().get("detail", detail)
                    except Exception:
                        pass
                    status.update(label="Benchmark failed", state="error")
                    st.error(f"⚠️ Benchmark error: {detail}")
                except requests.exceptions.Timeout:
                    status.update(label="Benchmark timed out", state="error")
                    st.error(f"⏳ The benchmark took too long (timeout: {st.session_state.per_model_timeout}s).")
                except Exception as error:
                    status.update(label="Benchmark failed", state="error")
                    st.error(f"⚠️ Unexpected error during benchmark: {error}")
        
    if st.session_state.best_model and st.session_state.latest_results:
        # If we have a benchmark result, find the query id
        st.markdown(
            f"<div class='fine-print'>Best response from <strong>{format_model_name(st.session_state.best_model)}</strong></div>",
            unsafe_allow_html=True,
        )
        recent_items = load_history(limit=1)
        if recent_items:
            recent_id = recent_items[0]["id"]
            # Streamlit native feedback component with version fallback
            if hasattr(st, "feedback"):
                feedback = st.feedback("thumbs", key=f"feedback_{recent_id}")
                if feedback is not None:
                    rating = 1 if feedback == 1 else -1
                    submit_feedback(recent_id, rating)
                    st.toast("Thanks for your feedback!")
            else:
                fb_col1, fb_col2, _ = st.columns([1, 1, 10])
                with fb_col1:
                    if st.button("👍", key=f"up_{recent_id}"):
                        submit_feedback(recent_id, 1)
                        st.toast("Thanks for your feedback!")
                with fb_col2:
                    if st.button("👎", key=f"down_{recent_id}"):
                        submit_feedback(recent_id, -1)
                        st.toast("Thanks for your feedback!")


with tabs[1]:
    st.subheader("🏪 Model Store")
    st.caption("Discover and install new models directly from the Ollama registry.")
    
    catalog = load_catalog()
    if not catalog.get("categories"):
        st.warning("Could not load catalog.json")
        
    categories = catalog.get("categories", [])
    if categories:
        category_names = [cat["name"] for cat in categories]
        cat_tabs = st.tabs(category_names)
        
        for i, cat in enumerate(categories):
            with cat_tabs[i]:
                models = cat.get("models", [])
                cols = st.columns(2)
                for j, model in enumerate(models):
                    col = cols[j % 2]
                    with col:
                        st.markdown(f"#### {model['name']} <span class='fine-print'>({model['size']})</span>", unsafe_allow_html=True)
                        st.caption(model["description"])
                        
                        is_installed = model["tag"] in st.session_state.available_models
                        if is_installed:
                            del_col1, del_col2 = st.columns([4, 1])
                            del_col1.button("✅ Installed", key=f"installed_{model['tag']}", disabled=True, width='stretch')
                            if del_col2.button("🗑️", key=f"del_{model['tag']}", help="Uninstall model"):
                                requests.delete(f"{API_URL}/models/{model['tag']}")
                                st.toast(f"Uninstalled {model['name']}")
                                refresh_runtime_state()
                                rerun_app()
                        else:
                            if st.button("⬇️ Download", key=f"dl_{model['tag']}", width='stretch'):
                                with st.status(f"Downloading {model['name']}...") as status:
                                    progress_bar = st.progress(0)
                                    status_text = st.empty()
                                    try:
                                        response = requests.post(f"{API_URL}/models/pull", json={"model_name": model["tag"]}, stream=True, timeout=300)
                                        response.raise_for_status()
                                        for line in response.iter_lines(decode_unicode=True):
                                            if line:
                                                try:
                                                    progress = json.loads(line)
                                                    if "error" in progress:
                                                        status.update(label=f"Failed: {progress['error']}", state="error")
                                                        break
                                                    
                                                    msg = progress.get("status", "")
                                                    if "total" in progress and progress["total"] > 0:
                                                        completed = progress.get("completed", 0)
                                                        total = progress.get("total", 1)
                                                        pct = int((completed / total) * 100)
                                                        progress_bar.progress(pct)
                                                        mb_done = completed / (1024*1024)
                                                        mb_total = total / (1024*1024)
                                                        status_text.text(f"{msg}: {mb_done:.1f}MB / {mb_total:.1f}MB ({pct}%)")
                                                    elif msg:
                                                        status_text.text(msg)
                                                except: pass
                                        else:
                                            progress_bar.progress(100)
                                            status_text.empty()
                                            status.update(label=f"Successfully installed {model['name']}!", state="complete")
                                            refresh_runtime_state()
                                            rerun_app()
                                    except Exception as e:
                                        status.update(label=f"Download failed: {e}", state="error")
                        st.markdown("<hr style='margin: 10px 0'>", unsafe_allow_html=True)

    st.subheader("📥 Custom Install")
    st.caption("Install any unlisted model by providing its exact Ollama tag.")
    dl_col1, dl_col2 = st.columns([3, 1])
    model_to_pull = dl_col1.text_input("Custom Model Tag", label_visibility="collapsed", placeholder="e.g. deepseek-coder:33b-instruct-q4_K_M")
    if dl_col2.button("Download Custom Model", width='stretch') and model_to_pull:
        with st.status(f"Pulling {model_to_pull}...") as status:
            progress_bar = st.progress(0)
            status_text = st.empty()
            try:
                response = requests.post(f"{API_URL}/models/pull", json={"model_name": model_to_pull}, stream=True, timeout=300)
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if line:
                        try:
                            progress = json.loads(line)
                            if "error" in progress:
                                status.update(label=f"Failed: {progress['error']}", state="error")
                                break
                            
                            msg = progress.get("status", "")
                            if "total" in progress and progress["total"] > 0:
                                completed = progress.get("completed", 0)
                                total = progress.get("total", 1)
                                pct = int((completed / total) * 100)
                                progress_bar.progress(pct)
                                mb_done = completed / (1024*1024)
                                mb_total = total / (1024*1024)
                                status_text.text(f"{msg}: {mb_done:.1f}MB / {mb_total:.1f}MB ({pct}%)")
                            elif msg:
                                status_text.text(msg)
                        except: pass
                else:
                    progress_bar.progress(100)
                    status_text.empty()
                    status.update(label=f"Successfully installed {model_to_pull}!", state="complete")
                    refresh_runtime_state()
                    rerun_app()
            except Exception as e:
                status.update(label=f"Download failed: {e}", state="error")
    
    st.divider()
    
    st.subheader("🗑️ Manage Installed Models")
    st.caption("Uninstall models to free up disk space.")
    
    installed = st.session_state.available_models
    if not installed:
        st.info("No models installed.")
    else:
        for m in installed:
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**{m}**")
            if c2.button("Uninstall", key=f"uninstall_mgr_{m}", width='stretch'):
                requests.delete(f"{API_URL}/models/{m}")
                st.toast(f"Uninstalled {m}")
                refresh_runtime_state()
                rerun_app()

    st.divider()

    st.subheader("Agent Store")
    agents_data = fetch_json("/agents") or []
    if not agents_data:
        st.info("No agents discovered. Check backend and Ollama.")
    else:
        stats = st.session_state.stats_info or load_stats()
        win_rates = stats.get("win_rate", {})
        
        cols = st.columns(3)
        for i, agent in enumerate(agents_data):
            col = cols[i % 3]
            model_name = agent["model_name"]
            wr = win_rates.get(model_name, 0.0)
            
            with col:
                st.markdown(f"""
                <div class="model-card">
                    <h3 style="margin-bottom:4px;">{agent['name']}</h3>
                    <div class="app-subtitle" style="margin-bottom:12px;">{agent['description']}</div>
                    <hr style="margin: 8px 0px;">
                    <strong>🏆 Win Rate: {wr}%</strong><br>
                    <span class="fine-print">Max Tokens: {agent['capabilities']['max_tokens']}</span><br>
                    <span class="fine-print">Framework: {agent['framework'].title()}</span><br>
                    <br>
                    <div style="display: flex; gap: 4px; flex-wrap: wrap;">
                        {"".join(f'<span class="status-pill">{t.replace("_", " ").title()}</span>' for t in agent['capabilities']['tasks'])}
                    </div>
                </div>
                """, unsafe_allow_html=True)


with tabs[2]:
    st.subheader("📊 Benchmarks & History Hub")
    bench_subtabs = st.tabs(["⚔️ Latest Benchmark", "📜 History Log", "📈 Analytics & Stats"])
    
    with bench_subtabs[0]:
        if not st.session_state.latest_results:
            st.markdown(
                """
                <div class='empty-panel'>
                    <h4>No comparison data available</h4>
                    <p>To use this feature, you need to run a benchmark with multiple models:</p>
                    <ol>
                        <li>Turn on <strong>Compare multiple models</strong> in the sidebar</li>
                        <li>Select at least 2 models</li>
                        <li>Send a new message in the Chat tab</li>
                    </ol>
                    <p>Alternatively, click on a multi-model run from your History.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            payload = build_export_payload()

            is_blind = st.session_state.get("blind_test_mode", False) and not st.session_state.get("blind_vote_cast", False)

            if not is_blind:
                # Fix 17: Show scoring formula for this task mode
                first_result = st.session_state.latest_results[0] if st.session_state.latest_results else {}
                scoring_weights = first_result.get("scoring_weights", {})
                if scoring_weights:
                    q = round(scoring_weights.get("quality", 0) * 100)
                    l = round(scoring_weights.get("latency", 0) * 100)
                    c = round(scoring_weights.get("cost", 0) * 100)
                    st.caption(f"📊 Scoring for **{st.session_state.task_mode}** mode: Quality **{q}%** · Speed **{l}%** · Cost **{c}%**")

                # Winner highlight banner
                if st.session_state.best_model:
                    winner_result = next(
                        (r for r in st.session_state.latest_results if r["model"] == st.session_state.best_model), {}
                    )
                    winner_reason = winner_result.get("winner_reason", "Scored highest overall")
                    st.success(f"🏆 **Winner: {st.session_state.best_model}** — {winner_reason}")

                table_rows = [
                    {
                        "🏅": "🏆 Best" if item["model"] == st.session_state.best_model else ("🥈" if len(st.session_state.latest_results) > 1 and item == st.session_state.latest_results[1] else "📊"),
                        "Model": format_model_name(item["model"]),
                        "Score": item["score"],
                        "Quality": round(item.get("quality", 0.0), 3),
                        "Latency ms": round(item["latency"], 2),
                        "TTFT ms": round(item.get("ttft_ms", 0.0), 1),
                        "Tokens/sec": item.get("tokens_per_sec", 0.0),
                        "Tokens": item["tokens"],
                        "Success": "✅" if item["success"] else "❌",
                    }
                    for item in st.session_state.latest_results
                ]
                st.dataframe(table_rows, hide_index=True, width='stretch')

                # Score bar chart for at-a-glance comparison
                if len(st.session_state.latest_results) > 1:
                    score_data = {format_model_name(item["model"]): item["score"] for item in st.session_state.latest_results if item["success"]}
                    if score_data:
                        st.bar_chart(score_data)

                export_col1, export_col2, export_col3, export_col4 = st.columns([1, 1, 1, 1])
                with export_col1:
                    st.download_button(
                        "⬇️ JSON",
                        data=json.dumps(payload, indent=2),
                        file_name="agent_benchmark_export.json",
                        mime="application/json",
                        width='stretch',
                    )
                with export_col2:
                    st.download_button(
                        "⬇️ Markdown",
                        data=build_markdown_export(payload),
                        file_name="agent_benchmark_export.md",
                        mime="text/markdown",
                        width='stretch',
                    )
                with export_col3:
                    import io, csv
                    output = io.StringIO()
                    writer = csv.DictWriter(output, fieldnames=["model", "score", "quality", "latency", "tokens", "success"])
                    writer.writeheader()
                    for row in table_rows:
                        writer.writerow({
                            "model": row["Model"],
                            "score": row["Score"],
                            "quality": row["Quality"],
                            "latency": row["Latency ms"],
                            "tokens": row["Tokens"],
                            "success": row["Success"],
                        })
                    st.download_button(
                        "⬇️ CSV",
                        data=output.getvalue(),
                        file_name="agent_benchmark_export.csv",
                        mime="text/csv",
                        width='stretch',
                    )
                with export_col4:
                    try:
                        html_text = build_html_export(payload)
                        st.download_button(
                            "⬇️ HTML",
                            data=html_text,
                            file_name="agent_benchmark_export.html",
                            mime="text/html",
                            width='stretch',
                        )
                    except Exception as e:
                        st.download_button("⬇️ HTML (Err)", data="error", disabled=True, width='stretch')

                if st.button("🔁 Rerun Benchmark", width='stretch'):
                    st.session_state.regenerate_prompt = payload["query_text"]
                    rerun_app()

            st.divider()
            if is_blind:
                st.warning("🙈 **Blind Test Mode is ACTIVE.** Read the responses below and vote for the best one to reveal the models and their scores!")
                
                # Shuffle models securely for blind mode but keeping deterministic order for this view
                blind_items = list(st.session_state.latest_results)
                import random
                rng = random.Random(hash(st.session_state.last_query))
                rng.shuffle(blind_items)
                
                for idx, item in enumerate(blind_items):
                    model_alias = f"Model {chr(65 + idx)}"
                    st.markdown(f"### {model_alias}")
                    with st.expander(f"Response from {model_alias}", expanded=True):
                        st.markdown(item["response"])
                    
                    if st.button(f"🏆 Vote for {model_alias}", key=f"vote_{idx}", width='stretch'):
                        # We override the best_model and score
                        st.session_state.blind_vote_cast = True
                        st.session_state.best_model = item["model"]
                        for r in st.session_state.latest_results:
                            if r["model"] == item["model"]:
                                r["score"] = 999
                                r["winner_reason"] = "Voted by human in Blind Test Arena"
                        st.toast(f"Voted for {item['model']}!")
                        rerun_app()
                    st.divider()
            else:
                num_models = len(st.session_state.latest_results)
                if num_models > 0:
                    cols = st.columns(num_models)
                    for idx, item in enumerate(st.session_state.latest_results):
                        with cols[idx]:
                            is_best = item["model"] == st.session_state.best_model
                            badge_icon = "🏆 Winner" if is_best else "📊 Candidate"
                            border_color = "#2563eb" if is_best else "#e2e8f0"
                            st.markdown(
                                f"""
                                <div class="model-card" style="border-left: 4px solid {border_color}; min-height: 100px;">
                                    <strong>{format_model_name(item['model'])}</strong> <span class="fine-print">({badge_icon})</span><br>
                                    <span class="fine-print">
                                    Score {item['score']} | Latency {round(item['latency'], 2)} ms |
                                    Tokens {item['tokens']} | {"✅ OK" if item['success'] else "❌ Failed"}
                                    </span>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.markdown(item["response"])



    with bench_subtabs[1]:
        st.subheader("📜 Benchmark History")
        search_query = st.text_input("🔍 Search history (query or model)...", value=st.session_state.history_search)
        if search_query != st.session_state.history_search:
            st.session_state.history_search = search_query
            rerun_app()
            
        history_items = load_history(limit=50, search=st.session_state.history_search)
        if not history_items:
            st.info("No saved benchmark history yet. Run a query in the Chat tab first.")
        else:
            rows = []
            for item in history_items:
                try:
                    rows.append({
                        "ID": item["id"],
                        "Query": item.get("query_text", ""),
                        "Best model": item.get("best_model", ""),
                        "Task Mode": item.get("task_mode", "N/A"),
                        "Score": round(float(item.get("best_score", 0)), 4),
                        "Latency ms": round(float(item.get("latency_ms", 0)), 2),
                        "Timestamp": item.get("timestamp", ""),
                    })
                except Exception:
                    pass
            if rows:
                event = st.dataframe(
                    rows, 
                    hide_index=True, 
                    width='stretch',
                    selection_mode="single-row",
                    on_select="rerun",
                    key="history_dataframe"
                )
                if event and hasattr(event, "selection") and event.selection and event.selection.get("rows"):
                    selected_row_idx = event.selection["rows"][0]
                    if selected_row_idx < len(history_items):
                        selected_id = history_items[selected_row_idx]["id"]
                        restore_history_item(fetch_history_detail(selected_id))


    with bench_subtabs[2]:
        # Fix 15: Date range filter & demo controls
        filter_col, btn_col, demo_col = st.columns([2, 1, 1])
        with filter_col:
            date_range = st.date_input(
                "Filter by date range",
                value=[],
                label_visibility="collapsed",
                help="Filter analytics charts by a specific date range"
            )
        with btn_col:
            if st.button("🌱 Inject Demo Data", width='stretch',
                         help="Adds synthetic benchmark runs. Your real history is NEVER deleted."):
                with st.spinner("Seeding demo data..."):
                    seed_history()
                    st.session_state.stats_info = load_stats()
                    st.session_state.history_items = load_history()
                    st.success("✅ Demo data injected! Marked [DEMO] — real data is untouched.")
                    rerun_app()
        with demo_col:
            # Fix 19: Clear only demo rows
            if st.button("🗑️ Clear Demo", width='stretch',
                         help="Removes only [DEMO] rows. Real history is preserved."):
                if clear_demo_data():
                    st.session_state.stats_info = load_stats()
                    st.session_state.history_items = load_history()
                    rerun_app()

        # Load stats with optional date filter
        start_date_str = ""
        end_date_str = ""
        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            start_date_str = str(date_range[0])
            end_date_str = str(date_range[1])
        stats = load_stats(start_date=start_date_str, end_date=end_date_str)
        total = stats.get("total_queries", 0)

        if total < 3:
            st.info("📊 Analytics unlocks after a few saved runs. Send some queries first, or use "
                    "**🌱 Inject Demo Data** to preview the charts.")

        metric_cols = st.columns(3)
        metric_cols[0].metric("Total runs", total)
        metric_cols[1].metric("Average latency", f"{round(stats.get('avg_latency_ms', 0), 2)} ms")
        metric_cols[2].metric("Average score", round(stats.get("avg_score", 0), 3))

        if stats.get("elo_rankings"):
            st.divider()
            st.markdown("### 🏆 ELO Leaderboard — Your Personal Model Rankings")
            st.caption("Only shown for models with **5+ benchmark runs** so ratings are statistically meaningful.")
            
            # Display top 3 models as metrics
            top_models = list(stats["elo_rankings"].items())[:3]
            if top_models:
                medal_cols = st.columns(len(top_models))
                medals = ["🥇 1st Place", "🥈 2nd Place", "🥉 3rd Place"]
                for idx, (m_name, m_data) in enumerate(top_models):
                    elo_v = round(m_data["elo"]) if isinstance(m_data, dict) else round(m_data)
                    medal_cols[idx].metric(medals[idx], format_model_name(m_name), f"ELO: {elo_v}")
            
            # Display full table
            elo_rows = []
            for rank_idx, (model_name, elo_data) in enumerate(stats["elo_rankings"].items()):
                elo_val = round(elo_data["elo"]) if isinstance(elo_data, dict) else round(elo_data)
                matches = elo_data.get("matches", "—") if isinstance(elo_data, dict) else "—"
                elo_rows.append({"Rank": f"#{rank_idx + 1}", "Model": format_model_name(model_name), "ELO Rating": elo_val, "Matches": matches})
            st.dataframe(elo_rows, hide_index=True, width='stretch')

        if stats.get("elo_pending"):
            with st.expander("⏳ Models building their rating (< 5 matches)", expanded=False):
                pending_rows = []
                for model_name, data in stats["elo_pending"].items():
                    pending_rows.append({
                        "Model": format_model_name(model_name),
                        "Current Matches": data.get("matches", 0),
                        "Still Needed": data.get("needed", "?")
                    })
                st.dataframe(pending_rows, hide_index=True, width='stretch')
                st.caption("Run more benchmarks with these models to unlock their ELO rating.")

        st.divider()
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            if stats.get("win_rate"):
                st.markdown("### 🏅 Win Rate by Model")
                wr_data = {format_model_name(k): v for k, v in stats["win_rate"].items()}
                st.bar_chart(wr_data)

        with chart_col2:
            if total >= 3 and stats.get("model_usage"):
                st.markdown("### 📊 Run Frequency")
                usage_data = {format_model_name(k): v for k, v in stats["model_usage"].items()}
                st.bar_chart(usage_data)
                
        if total >= 3 and stats.get("daily_queries"):
            st.markdown("### 📈 Daily Activity")
            daily = {item["day"]: item["queries"] for item in stats["daily_queries"]}
            st.line_chart(daily)

with tabs[3]:
    st.subheader("⚙️ Generation Settings")
    st.caption("These settings apply to every query you send.")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        old_prompt = st.session_state.custom_system_prompt
        st.session_state.custom_system_prompt = st.text_area(
            "Custom System Prompt",
            value=st.session_state.custom_system_prompt,
            placeholder="Override the default system prompt here... (Leave blank to use default)",
            height=100
        )
    with col2:
        def handle_save_template():
            if st.session_state.get("template_title_input") and st.session_state.get("custom_system_prompt"):
                create_prompt(st.session_state.template_title_input, st.session_state.custom_system_prompt)
                st.session_state.prompt_templates = fetch_prompts()
                # Safely clear the inputs inside the callback (Streamlit will auto-rerun)
                st.session_state.template_title_input = ""
                st.session_state.custom_system_prompt = ""
                st.session_state._template_saved_toast = True

        st.text_input("Save as template", placeholder="Template title...", key="template_title_input")
        st.button("💾 Save Template", width='stretch', on_click=handle_save_template)
        
        if st.session_state.get("_template_saved_toast"):
            st.toast("Template saved!")
            st.session_state._template_saved_toast = False
    col_t1 = st.columns([1, 1])[0]
    with col_t1:
        st.session_state.per_model_timeout = st.slider(
            "⏱️ Timeout (sec)",
            min_value=30,
            max_value=600,
            value=st.session_state.per_model_timeout,
            step=30,
            help="Max wait time for a model."
        )
        st.caption(f"Current: **{st.session_state.per_model_timeout}** seconds")

    st.divider()
    st.markdown("### ☁️ Cloud Provider Settings (Optional API)")
    st.caption("Host this app 24/7 without local Ollama by connecting to a free Cloud API (e.g., Groq, Together AI).")
    
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.session_state.use_cloud = st.toggle("Enable Cloud Provider (Overrides Local Ollama)", value=st.session_state.use_cloud)
        provider_opts = ["Groq", "Together AI", "OpenAI", "Custom"]
        curr_prov = st.session_state.cloud_provider if st.session_state.cloud_provider in provider_opts else "Custom"
        
        def on_prov_change():
            new_prov = st.session_state.prov_sel
            st.session_state.cloud_provider = new_prov
            if new_prov == "Groq":
                st.session_state.cloud_base_url = "https://api.groq.com/openai/v1"
            elif new_prov == "Together AI":
                st.session_state.cloud_base_url = "https://api.together.xyz/v1"
            elif new_prov == "OpenAI":
                st.session_state.cloud_base_url = "https://api.openai.com/v1"
                
        st.selectbox("Provider", options=provider_opts, index=provider_opts.index(curr_prov), key="prov_sel", on_change=on_prov_change, disabled=not st.session_state.use_cloud)

    with col_c2:
        st.session_state.cloud_base_url = st.text_input("Base URL (OpenAI Compatible)", value=st.session_state.cloud_base_url, disabled=not st.session_state.use_cloud)
        st.session_state.cloud_api_key = st.text_input("API Key (Secure)", value=st.session_state.cloud_api_key, type="password", disabled=not st.session_state.use_cloud)

    if old_prompt != st.session_state.custom_system_prompt or st.button("💾 Save Cloud Config"):
        save_ui_config({
            "custom_system_prompt": st.session_state.custom_system_prompt,
            "temperature": 0.7,
            "max_tokens": 1024,
            "per_model_timeout": st.session_state.per_model_timeout,
            "use_cloud": st.session_state.use_cloud,
            "cloud_provider": st.session_state.cloud_provider,
            "cloud_base_url": st.session_state.cloud_base_url,
            "cloud_api_key": st.session_state.cloud_api_key
        })
        if "Save Cloud Config" in st.session_state:
            st.toast("Settings saved!")

# Fix 11: Auto-focus chat input
import streamlit.components.v1 as components
components.html(
    """
    <script>
    const doc = window.parent.document;
    const input = doc.querySelector('textarea[data-testid="stChatInputTextArea"]');
    if (input && !input.hasAttribute("data-custom-bind")) {
        input.setAttribute("data-custom-bind", "true");
        input.focus();
    }
    </script>
    """,
    height=0,
)

if st.session_state.get("show_reset_success"):
    st.session_state.show_reset_success = False
    st.toast("✅ Chat cleared! Please click the 'Chat' tab above to return.")
