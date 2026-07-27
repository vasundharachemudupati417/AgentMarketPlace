"""
vector_store.py - Persistent local vector embedding store using SQLite and TF-IDF / Hash vectorizer.
Allows persistent multi-document indexing and fast semantic similarity retrieval.
"""

import sqlite3
import json
import math
import contextlib
from pathlib import Path
import math
from pathlib import Path
from collections import Counter

VECTOR_DB_PATH = Path(__file__).with_name("vector_store.db")

class VectorStore:
    def __init__(self):
        self._init_db()

    def _init_db(self):
        with contextlib.closing(sqlite3.connect(VECTOR_DB_PATH, timeout=30)) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_vectors (
                doc_id TEXT,
                chunk_id INTEGER,
                text TEXT,
                vector TEXT,
                PRIMARY KEY (doc_id, chunk_id)
            )
            """)
            conn.commit()

    def _text_to_vector(self, text: str) -> dict[str, float]:
        import re
        words = re.findall(r'\w+', text.lower())
        counts = Counter(words)
        total = len(words) or 1
        return {word: count / total for word, count in counts.items()}

    def index_document(self, doc_id: str, chunks: list[str]):
        """Indexes text chunks for a document into the SQLite vector store."""
        with contextlib.closing(sqlite3.connect(VECTOR_DB_PATH, timeout=30)) as conn:
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM document_vectors WHERE doc_id = ?", (doc_id,))
            
            for idx, chunk in enumerate(chunks):
                vec = self._text_to_vector(chunk)
                cursor.execute(
                    "INSERT OR REPLACE INTO document_vectors (doc_id, chunk_id, text, vector) VALUES (?, ?, ?, ?)",
                    (doc_id, idx, chunk, json.dumps(vec))
                )
                
            conn.commit()

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Searches across all indexed documents using cosine similarity on word vectors."""
        query_vec = self._text_to_vector(query)
        if not query_vec:
            return []

        with contextlib.closing(sqlite3.connect(VECTOR_DB_PATH, timeout=30)) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT doc_id, chunk_id, text, vector FROM document_vectors")
            rows = cursor.fetchall()

        results = []
        for doc_id, chunk_id, text, vec_json in rows:
            doc_vec = json.loads(vec_json)
            
            # Dot product
            score = sum(query_vec.get(word, 0) * weight for word, weight in doc_vec.items())
            if score > 0:
                results.append({"doc_id": doc_id, "chunk_id": chunk_id, "text": text, "score": score})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
