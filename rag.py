"""
rag.py - Retrieval-Augmented Generation module for document processing.
Supports Hybrid RAG (BM25 Lexical Keyword Search + Dense Embeddings) 
combined using Reciprocal Rank Fusion (RRF).
"""

import re
import math
import json
import functools
from collections import Counter
from vector_store import VectorStore

OLLAMA_HOST = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text"


@functools.lru_cache(maxsize=2000)
def _get_ollama_embedding(text: str, embed_model: str) -> list[float] | None:
    """Returns a semantic embedding vector from Ollama, or None if unavailable."""
    try:
        import urllib.request
        payload = json.dumps({"model": embed_model, "prompt": text}).encode()
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            result = json.loads(resp.read().decode())
            return result.get("embedding")
    except Exception:
        return None


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Computes cosine similarity between two float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


class SimpleRAG:
    """
    Hybrid RAG Engine (BM25 Okapi + Dense Vector Search + Reciprocal Rank Fusion).
    """
    def __init__(self, chunk_size: int = 600, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap
        # BM25 Hyperparameters
        self.k1 = 1.5
        self.b = 0.75

    def chunk_text(self, text: str) -> list[str]:
        """Splits text into overlapping chunks."""
        if not text:
            return []
        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk.strip())
            start += self.chunk_size - self.overlap
        return [c for c in chunks if c]

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r'\b[a-zA-Z0-9]{2,}\b', text.lower())

    def _score_bm25(self, query_tokens: list[str], corpus_chunks: list[list[str]]) -> list[float]:
        """
        Computes BM25 Okapi score for each chunk against the query.
        """
        N = len(corpus_chunks)
        if N == 0:
            return []

        doc_lens = [len(c) for c in corpus_chunks]
        avgdl = sum(doc_lens) / float(N) if N > 0 else 1.0

        # Calculate Document Frequencies (DF)
        df = Counter()
        for chunk in corpus_chunks:
            unique_terms = set(chunk)
            for term in unique_terms:
                df[term] += 1

        scores = []
        for idx, chunk_tokens in enumerate(corpus_chunks):
            doc_len = doc_lens[idx]
            chunk_counts = Counter(chunk_tokens)
            score = 0.0
            for term in query_tokens:
                if term in chunk_counts:
                    f = chunk_counts[term]
                    # Inverse Document Frequency (IDF)
                    n_q = df.get(term, 0)
                    idf = math.log((N - n_q + 0.5) / (n_q + 0.5) + 1.0)
                    # BM25 Term Weighting
                    numerator = f * (self.k1 + 1.0)
                    denominator = f + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                    score += idf * (numerator / denominator)
            scores.append(score)
        return scores

    def retrieve(self, document_text: str, query: str, top_k: int = 4, embed_model: str = "nomic-embed-text", threshold: float = 0.0, doc_id: str = "upload") -> str:
        """
        Retrieves top K chunks using Hybrid Search (BM25 + Dense Vectors) fused via Reciprocal Rank Fusion (RRF).
        """
        chunks = self.chunk_text(document_text)
        if not chunks:
            return ""
        if len(chunks) <= top_k:
            return "\n\n--- Relevant Document Excerpt ---\n" + "\n\n".join(chunks)

        query_tokens = self._tokenize(query)
        corpus_tokens = [self._tokenize(c) for c in chunks]

        # ── 1. BM25 Lexical Keyword Ranking ─────────────────────────────────────
        bm25_scores = self._score_bm25(query_tokens, corpus_tokens)
        bm25_ranked = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)
        bm25_rank_map = {chunk_idx: rank + 1 for rank, chunk_idx in enumerate(bm25_ranked)}

        # ── 2. Vector / Semantic Embedding Ranking ──────────────────────────────
        query_embedding = _get_ollama_embedding(query, embed_model)
        vector_rank_map = {}
        semantic_scores = {}
        
        # Always index chunks into persistent VectorStore SQLite
        try:
            vs = VectorStore()
            vs.index_document(doc_id, chunks)
            results = vs.search(query, top_k=len(chunks))
            text_to_idx = {c: i for i, c in enumerate(chunks)}
            for rank, res in enumerate(results):
                c_idx = text_to_idx.get(res["text"])
                if c_idx is not None:
                    vector_rank_map[c_idx] = rank + 1
        except Exception:
            pass

        if query_embedding:
            for i, c in enumerate(chunks):
                chunk_embedding = _get_ollama_embedding(c[:400], embed_model)
                if chunk_embedding:
                    sim = _cosine_similarity(query_embedding, chunk_embedding)
                    semantic_scores[i] = sim
            
            vec_ranked = sorted(range(len(chunks)), key=lambda i: semantic_scores.get(i, 0.0), reverse=True)
            for rank, c_idx in enumerate(vec_ranked):
                prev_rank = vector_rank_map.get(c_idx, len(chunks))
                vector_rank_map[c_idx] = min(prev_rank, rank + 1)
            method = "Hybrid (BM25 + Dense Embeddings + Persistent Vector Store)"
        else:
            method = "Hybrid (BM25 + TF-IDF Vector Fusion)"

        # ── 3. Reciprocal Rank Fusion (RRF) ──────────────────────────────────────
        rrf_k = 60
        rrf_scores = []
        for idx in range(len(chunks)):
            r_bm25 = bm25_rank_map.get(idx, len(chunks))
            r_vec = vector_rank_map.get(idx, len(chunks))
            score = (1.0 / (rrf_k + r_bm25)) + (1.0 / (rrf_k + r_vec))
            rrf_scores.append((score, idx))

        rrf_scores.sort(key=lambda x: x[0], reverse=True)
        
        # Filter by threshold (using semantic similarity)
        final_chunks = []
        for _, idx in rrf_scores:
            sim_score = semantic_scores.get(idx, 0.0)
            if sim_score >= threshold:
                final_chunks.append(chunks[idx])
            if len(final_chunks) == top_k:
                break

        if not final_chunks:
            return ""

        header = f"--- Relevant Document Excerpts [{method} via RRF] ---"
        return f"\n{header}\n" + "\n\n".join(final_chunks)

def index_workspace(directory_path: str, embed_model: str = "nomic-embed-text") -> dict:
    import os
    if not os.path.exists(directory_path) or not os.path.isdir(directory_path):
        return {"status": "error", "message": f"Directory not found: {directory_path}"}
        
    vs = VectorStore()
    rag = SimpleRAG()
    
    valid_exts = {'.py', '.js', '.ts', '.html', '.css', '.md', '.txt', '.json', '.csv', '.java', '.cpp', '.c', '.h', '.go', '.rs'}
    
    files_indexed = 0
    chunks_indexed = 0
    
    for root, _, files in os.walk(directory_path):
        if '.git' in root or 'node_modules' in root or '__pycache__' in root or 'venv' in root or '.env' in root:
            continue
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in valid_exts:
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        text = f.read()
                    chunks = rag.chunk_text(text)
                    if chunks:
                        doc_id = os.path.relpath(filepath, directory_path)
                        vs.index_document(doc_id, chunks)
                        files_indexed += 1
                        chunks_indexed += len(chunks)
                except Exception:
                    pass
                    
    return {"status": "success", "files": files_indexed, "chunks": chunks_indexed, "message": f"Indexed {files_indexed} files ({chunks_indexed} chunks) into persistent workspace."}

def retrieve_from_workspace(query: str, top_k: int = 4) -> str:
    try:
        vs = VectorStore()
        results = vs.search(query, top_k=top_k)
        if not results:
            return ""
        
        excerpts = []
        for r in results:
            excerpts.append(f"File: {r['doc_id']}\n{r['text']}")
            
        header = f"--- Persistent Workspace Context (RAG) ---"
        return f"\n{header}\n" + "\n\n".join(excerpts)
    except Exception:
        return ""
