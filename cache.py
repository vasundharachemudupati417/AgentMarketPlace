import sqlite3
import json
import hashlib
from pathlib import Path
from datetime import datetime

CACHE_DB_PATH = Path(__file__).with_name("cache.db")

def init_cache_db():
    conn = sqlite3.connect(CACHE_DB_PATH, timeout=30)
    cursor = conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS response_cache (
        query_hash TEXT PRIMARY KEY,
        response_chunks TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    conn.close()

init_cache_db()

def _generate_hash(payload: dict) -> str:
    # Hash everything except variable states like timestamps or history that might break exact matches if handled poorly.
    # We will strictly hash the exact payload provided to chat/stream.
    hash_payload = {
        "model": payload.get("model"),
        "query_text": payload.get("query_text"),
        "task_mode": payload.get("task_mode"),
        "temperature": payload.get("temperature"),
        "max_tokens": payload.get("max_tokens"),
        "custom_system_prompt": payload.get("custom_system_prompt"),
        "messages": payload.get("history_messages", []),
        "use_web_search": payload.get("use_web_search", False)
    }
    payload_str = json.dumps(hash_payload, sort_keys=True)
    return hashlib.sha256(payload_str.encode("utf-8")).hexdigest()

def get_cached_response(payload: dict):
    query_hash = _generate_hash(payload)
    try:
        conn = sqlite3.connect(CACHE_DB_PATH, timeout=5)
        cursor = conn.cursor()
        cursor.execute("SELECT response_chunks FROM response_cache WHERE query_hash=?", (query_hash,))
        row = cursor.fetchone()
        conn.close()
        if row:
            return json.loads(row[0])
    except Exception as e:
        print(f"Cache read error: {e}")
    return None

def set_cached_response(payload: dict, chunks: list):
    query_hash = _generate_hash(payload)
    try:
        conn = sqlite3.connect(CACHE_DB_PATH, timeout=5)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO response_cache (query_hash, response_chunks) VALUES (?, ?)",
            (query_hash, json.dumps(chunks))
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Cache write error: {e}")
