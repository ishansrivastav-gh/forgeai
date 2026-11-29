"""Hybrid retrieval: BM25 (rank_bm25) + MiniLM embeddings (sentence-transformers).

score = alpha * dense + (1 - alpha) * bm25, both min-max normalised per query.
The four optimizer levers are chunk_size, overlap, top_k and alpha.
If the embedding model cannot load (offline machine), the index falls back to
BM25-only and says so loudly instead of crashing an unattended run.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from forge.ingest import ROOT, Chunk, chunk_documents, load_folder, resolve_dir
from forge.schemas import RetrievalParams

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # noisy on Windows
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CACHE_DIR = ROOT / ".cache" / "embeddings"

_STOP = set("a an and are as at be by can do does for from has have how i if in is it its me my "
            "of on or our so that the their them there this to was we what when where which who "
            "will with you your".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


# ------------------------------------------------------------------ embedder (lazy, shared)
class _Embedder:
    _model = None
    _failed: str | None = None

    @classmethod
    def get(cls):
        if cls._model is None and cls._failed is None:
            try:
                from sentence_transformers import SentenceTransformer
                cls._model = SentenceTransformer(EMBED_MODEL, device="cpu")
            except Exception as e:
                cls._failed = f"{type(e).__name__}: {e}"
                print(f"[retrieval] WARNING embeddings disabled, using BM25 only ({cls._failed[:200]})",
                      file=sys.stderr)
        return cls._model

    @classmethod
    def encode(cls, texts: list[str]) -> np.ndarray | None:
        model = cls.get()
        if model is None:
            return None
        key = hashlib.sha1((EMBED_MODEL + "\x00" + "\x00".join(texts)).encode("utf-8")).hexdigest()
        path = CACHE_DIR / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vecs = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype=np.float32)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        return vecs


# ------------------------------------------------------------------ index
@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25: float
    dense: float

    def to_dict(self) -> dict:
        return {**self.chunk.to_dict(), "score": round(self.score, 4),
                "bm25": round(self.bm25, 4), "dense": round(self.dense, 4)}


class HybridIndex:
    def __init__(self, chunks: list[Chunk], alpha: float = 0.5):
        if not chunks:
            raise ValueError("cannot build an index with no chunks")
        self.chunks = chunks
        self.alpha = alpha
        self.bm25 = BM25Okapi([tokenize(c.text) or ["_empty_"] for c in chunks])
        # prefix the doc name so "nordhaven" or "leave policy" also matches semantically
        self.vectors = _Embedder.encode([f"{c.doc}: {c.text}" for c in chunks])
        self.dense_ok = self.vectors is not None

    def search(self, query: str, top_k: int = 5, alpha: float | None = None) -> list[Hit]:
        a = self.alpha if alpha is None else alpha
        bm = _minmax(np.asarray(self.bm25.get_scores(tokenize(query) or ["_empty_"]), dtype=np.float32))
        if self.dense_ok:
            q = _Embedder.encode([query])[0]
            dn = _minmax(self.vectors @ q)
        else:
            dn, a = np.zeros_like(bm), 0.0
        scores = a * dn + (1 - a) * bm
        order = np.argsort(-scores)[:top_k]
        return [Hit(self.chunks[i], float(scores[i]), float(bm[i]), float(dn[i])) for i in order]

    def docs(self) -> list[str]:
        return sorted({c.doc for c in self.chunks})


_INDEX_CACHE: dict[tuple, HybridIndex] = {}


def build_index(data_dir: str | Path, params: RetrievalParams | None = None) -> HybridIndex:
    """Index for a folder + params. Cached per (folder, chunk_size, overlap); alpha applies at search."""
    params = params or RetrievalParams()
    folder = resolve_dir(data_dir)
    key = (str(folder), params.chunk_size, params.overlap)
    if key not in _INDEX_CACHE:
        chunks = chunk_documents(load_folder(folder), params.chunk_size, params.overlap)
        _INDEX_CACHE[key] = HybridIndex(chunks, params.alpha)
    idx = _INDEX_CACHE[key]
    idx.alpha = params.alpha
    return idx


def format_context(hits: list[Hit], max_chars: int = 6000) -> str:
    """Render hits for an agent prompt, with the ids the agent must cite."""
    out, used = [], 0
    for h in hits:
        page = f", page {h.chunk.page}" if h.chunk.page else ""
        block = f"[doc: {h.chunk.doc} | chunk_id: {h.chunk.id}{page}]\n{h.chunk.text}"
        if used + len(block) > max_chars and out:
            break
        out.append(block)
        used += len(block)
    return "\n\n---\n\n".join(out)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/hr_policy"
    query = sys.argv[2] if len(sys.argv) > 2 else "How many days of annual leave can I carry forward?"
    params = RetrievalParams(top_k=int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    idx = build_index(folder, params)
    print(f"{len(idx.chunks)} chunks from {len(idx.docs())} docs | embeddings: "
          f"{'ON (' + EMBED_MODEL + ')' if idx.dense_ok else 'OFF -> BM25 only'} | alpha={params.alpha}")
    print(f"Q: {query}\n")
    for rank, h in enumerate(idx.search(query, params.top_k), 1):
        print(f"{rank}. {h.chunk.id:<38} score={h.score:.3f} (bm25={h.bm25:.2f}, dense={h.dense:.2f})")
        print("   " + h.chunk.text[:220].replace("\n", " ") + "...\n")
    print("retrieval OK")
