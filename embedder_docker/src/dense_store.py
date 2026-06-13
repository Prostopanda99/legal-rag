# -*- coding: utf-8 -*-
"""
dense_store.py — хранение и точный поиск плотных эмбеддингов.

Векторы хранятся в .npz (id + матрица эмбеддингов). Поиск — точный косинус
(brute-force на numpy). Для корпуса в десятки тысяч чанков это миллисекунды и
даёт точный результат (без приближения ANN). Формат переносим между ОС —
в отличие от бинарного HNSW-индекса ChromaDB.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_dense(path: Path, ids: list[str], embeddings: np.ndarray,
               fp16: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    emb = embeddings.astype(np.float16 if fp16 else np.float32)
    np.savez(path, ids=np.array(ids, dtype=object), embeddings=emb)


def _l2(arr: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return arr / n


class DenseIndex:
    """Загружает .npz и ищет ближайшие по косинусу (точно)."""

    def __init__(self, path: Path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Нет dense-индекса: {path}. Постройте indexer.py dense "
                f"или перенесите .npz в {path.parent}.")
        d = np.load(path, allow_pickle=True)
        self.ids: list[str] = [str(x) for x in d["ids"].tolist()]
        self.emb = _l2(d["embeddings"].astype(np.float32))   # нормируем для косинуса
        self.dim = self.emb.shape[1]

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query_vec: np.ndarray, n: int) -> list[tuple[str, float]]:
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        nrm = np.linalg.norm(q)
        if nrm:
            q = q / nrm
        sims = self.emb @ q                       # косинус (всё нормировано)
        n = min(n, len(sims))
        top = np.argpartition(-sims, n - 1)[:n]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]
