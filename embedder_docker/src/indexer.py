# -*- coding: utf-8 -*-
"""
indexer.py — построение индексов для retrieval.

Dense : эмбеддинги чанков → .npz (id + нормированные векторы; поиск — точный
        косинус, см. dense_store.py).
Sparse: BM25Okapi (k1=1.5, b=0.75) с опциональной лемматизацией (pymorphy3).

BM25-индексы не требуют нейросети и строятся быстро; dense-индексы используют
Embedder (sentence-transformers).

Запуск:
    python src/indexer.py bm25  --chunking structural --lemmatize
    python src/indexer.py dense --chunking structural --model USER-bge-m3
    python src/indexer.py all          # все индексы матрицы экспериментов
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
import time
from pathlib import Path

from rank_bm25 import BM25Okapi
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src.text_utils import preprocess

try:
    sys.stdout.reconfigure(encoding="utf-8")        # безопасно и идемпотентно
except Exception:
    pass


# --------------------------------------------------------------------------- #
#  Загрузка чанков
# --------------------------------------------------------------------------- #
def load_chunks(chunking: str) -> list[dict]:
    path = C.chunks_path(chunking)
    if not path.exists():
        raise FileNotFoundError(f"Нет файла чанков: {path}. Запустите chunker.py.")
    return [json.loads(l) for l in path.open(encoding="utf-8")]


# --------------------------------------------------------------------------- #
#  BM25 (sparse)
# --------------------------------------------------------------------------- #
def build_bm25(chunking: str, lemmatize: bool, skip_existing: bool = False) -> Path:
    name = C.bm25_name(chunking, lemmatize)
    out = C.BM25_DIR / f"{name}.pkl"
    if skip_existing and out.exists():
        print(f"[bm25] {name}: уже есть, пропуск")
        return out
    chunks = load_chunks(chunking)
    print(f"[bm25] {name}: токенизация {len(chunks)} чанков "
          f"(lemmatize={lemmatize}) …")
    t0 = time.time()
    tokenized, ids, doc_ids, doc_types = [], [], [], []
    for ch in tqdm(chunks, desc=f"bm25:{name}", unit="chunk"):
        tokenized.append(preprocess(ch["text"], lemmatize=lemmatize))
        ids.append(ch["chunk_id"])
        doc_ids.append(ch["doc_id"])
        doc_types.append(ch["doc_type"])

    bm25 = BM25Okapi(tokenized, k1=C.BM25_K1, b=C.BM25_B)
    C.BM25_DIR.mkdir(parents=True, exist_ok=True)
    out = C.BM25_DIR / f"{name}.pkl"
    with out.open("wb") as f:
        pickle.dump({
            "bm25": bm25,
            "chunk_ids": ids,
            "doc_ids": doc_ids,
            "doc_types": doc_types,
            "lemmatize": lemmatize,
            "chunking": chunking,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[bm25] {name}: готово за {time.time() - t0:.1f}s → {out.name}")
    return out


# --------------------------------------------------------------------------- #
#  Dense (.npz: id + векторы; поиск — точный косинус, см. dense_store.py)
# --------------------------------------------------------------------------- #
def build_dense(chunking: str, model_key: str, batch_add: int = 2000,
                skip_existing: bool = False) -> str:
    from src.embedder import make_embedder
    from src.dense_store import save_dense

    coll_name = C.collection_name(chunking, model_key)
    out = C.dense_path(chunking, model_key)

    if skip_existing and out.exists():
        print(f"[dense] {coll_name}: уже есть ({out.name}), пропуск")
        return coll_name

    chunks = load_chunks(chunking)
    print(f"[dense] {coll_name}: {len(chunks)} чанков, модель {model_key}")
    embedder = make_embedder(model_key)
    texts = [ch["text"] for ch in chunks]
    ids = [ch["chunk_id"] for ch in chunks]
    t0 = time.time()
    embeddings = embedder.encode_docs(texts, show_progress=True)
    print(f"[dense] эмбеддинги за {time.time() - t0:.1f}s, shape={embeddings.shape}")

    save_dense(out, ids, embeddings, fp16=True)
    print(f"[dense] {coll_name}: сохранено {len(ids)} векторов → {out}")
    return coll_name


# --------------------------------------------------------------------------- #
#  Построение всей матрицы
# --------------------------------------------------------------------------- #
def build_all() -> None:
    dense_needed, bm25_needed = set(), set()
    for cfg in C.EXPERIMENTS.values():
        dense_needed.add((cfg["chunking"], cfg["model"]))
        if cfg["retrieval"] == "hybrid":
            bm25_needed.add((cfg["chunking"], cfg["lemmatize"]))

    print(f"BM25 индексов: {len(bm25_needed)} | Dense коллекций: {len(dense_needed)}")
    for chunking, lemma in sorted(bm25_needed):
        build_bm25(chunking, lemma)
    for chunking, model in sorted(dense_needed):
        build_dense(chunking, model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("bm25", "dense", "all"))
    ap.add_argument("--chunking", default="structural")
    ap.add_argument("--model", default="USER-bge-m3")
    ap.add_argument("--lemmatize", action="store_true")
    args = ap.parse_args()

    if args.mode == "bm25":
        build_bm25(args.chunking, args.lemmatize)
    elif args.mode == "dense":
        build_dense(args.chunking, args.model)
    else:
        build_all()


if __name__ == "__main__":
    main()
