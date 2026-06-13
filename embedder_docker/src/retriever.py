# -*- coding: utf-8 -*-
"""
retriever.py — поиск: dense (точный косинус) + sparse (BM25) + слияние RRF.

Dense: точный косинусный поиск по .npz (dense_store.DenseIndex) — переносим
между ОС и точен (без приближения ANN). Sparse: BM25Okapi (+ леммы pymorphy3).

Reciprocal Rank Fusion (Cormack et al., 2009):
    score(d) = Σ_i  w_i / (k + rank_i(d)),   k = 60,  dense=0.6, sparse=0.4
Чанки постановлений Пленума получают буст ×1.3 к итоговому score.

Режимы: dense (Baseline-1/2, Adapted-A) и hybrid (Adapted-B/C/D).

Пример:
    from src.retriever import Retriever
    r = Retriever.from_experiment("Adapted-C")
    hits = r.search("срок обращения в суд по спорам об увольнении", top_k=10)
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field

import numpy as np

from src import config as C


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    doc_type: str
    score: float
    text: str = ""
    metadata: dict = field(default_factory=dict)


class Retriever:
    def __init__(self, chunking: str, model_key: str, retrieval: str,
                 lemmatize: bool, name: str = ""):
        self.chunking = chunking
        self.model_key = model_key
        self.retrieval = retrieval
        self.lemmatize = lemmatize
        self.name = name or f"{chunking}/{model_key}/{retrieval}"

        # тексты и метаданные чанков (для гидрации результатов и doc_type)
        self.chunk_idx = self._load_chunks(chunking)

        # dense-индекс (.npz) + кодировщик запросов
        from src.dense_store import DenseIndex
        from src.embedder import make_embedder
        self.dense = DenseIndex(C.dense_path(chunking, model_key))
        self.embedder = make_embedder(model_key)

        # sparse
        self.bm25 = None
        if retrieval == "hybrid":
            self._load_bm25()

    @classmethod
    def from_experiment(cls, exp_name: str,
                        model_override: str | None = None) -> "Retriever":
        cfg = C.EXPERIMENTS[exp_name]
        model = model_override or cfg["model"]
        return cls(cfg["chunking"], model, cfg["retrieval"],
                   cfg["lemmatize"], name=exp_name)

    @staticmethod
    def _load_chunks(chunking: str) -> dict[str, tuple[str, dict]]:
        path = C.chunks_path(chunking)
        if not path.exists():
            raise FileNotFoundError(f"Нет {path}. Запустите chunker.py.")
        idx = {}
        for line in path.open(encoding="utf-8"):
            ch = json.loads(line)
            idx[ch["chunk_id"]] = (ch["text"], ch["metadata"])
        return idx

    def _load_bm25(self) -> None:
        path = C.BM25_DIR / f"{C.bm25_name(self.chunking, self.lemmatize)}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Нет BM25-индекса: {path}. Запустите indexer.py bm25.")
        with path.open("rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.bm25_ids = data["chunk_ids"]
        self.bm25_doctypes = data["doc_types"]

    # ------------------------------------------------------------------ #
    def _doc_type(self, cid: str) -> str:
        _, meta = self.chunk_idx.get(cid, ("", {}))
        return meta.get("doc_type", "")

    def _dense_search(self, query: str, n: int) -> list[tuple[str, str]]:
        qv = self.embedder.encode_queries([query])[0]
        return [(cid, self._doc_type(cid)) for cid, _s in self.dense.search(qv, n)]

    def _sparse_search(self, query: str, n: int) -> list[tuple[str, str]]:
        from src.text_utils import preprocess
        toks = preprocess(query, lemmatize=self.lemmatize)
        scores = self.bm25.get_scores(toks)
        top = np.argsort(scores)[::-1][:n]
        return [(self.bm25_ids[i], self.bm25_doctypes[i]) for i in top
                if scores[i] > 0]

    @staticmethod
    def _rrf(ranked: list[tuple[str, str]], weight: float,
             k: int = C.RRF_K) -> dict[str, float]:
        out: dict[str, float] = {}
        for rank, (cid, _dt) in enumerate(ranked, start=1):
            out[cid] = out.get(cid, 0.0) + weight / (k + rank)
        return out

    def search(self, query: str, top_k: int = C.TOP_K, pool: int = 50) -> list[Hit]:
        pool = max(pool, top_k * 5)
        doc_type_of: dict[str, str] = {}

        dense = self._dense_search(query, pool)
        for cid, dt in dense:
            doc_type_of[cid] = dt

        if self.retrieval == "hybrid":
            sparse = self._sparse_search(query, pool)
            for cid, dt in sparse:
                doc_type_of.setdefault(cid, dt)
            fused = self._rrf(dense, C.W_DENSE)
            for cid, s in self._rrf(sparse, C.W_SPARSE).items():
                fused[cid] = fused.get(cid, 0.0) + s
        else:
            fused = self._rrf(dense, 1.0)        # dense-only

        for cid in fused:                        # буст Пленума
            if doc_type_of.get(cid) == "plenum":
                fused[cid] *= C.PLENUM_BOOST

        ranked_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return self._hydrate(ranked_ids, fused)

    def _hydrate(self, ids: list[str], scores: dict[str, float]) -> list[Hit]:
        hits = []
        for cid in ids:
            text, meta = self.chunk_idx.get(cid, ("", {}))
            hits.append(Hit(
                chunk_id=cid,
                doc_id=meta.get("doc_id", cid.split("__")[0]),
                doc_type=meta.get("doc_type", ""),
                score=float(scores[cid]),
                text=text,
                metadata=meta,
            ))
        return hits


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    r = Retriever.from_experiment("Adapted-C")
    q = "восстановление на работе при сокращении штата, преимущественное право"
    for i, h in enumerate(r.search(q, top_k=5), 1):
        print(f"{i}. [{h.score:.4f}] {h.doc_id} ({h.doc_type}) "
              f"{h.metadata.get('court', '')[:40]}")
        print("   ", h.text[:160].replace("\n", " "), "…")
