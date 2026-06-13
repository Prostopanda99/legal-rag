# -*- coding: utf-8 -*-
"""
run_all.py — оркестратор полного пайплайна построения индексов.

Этапы: парсинг → чанкинг → BM25 → dense-эмбеддинги (.npz).
Идемпотентно: уже готовые артефакты пропускаются (если не --force).
Авто-использует GPU (CUDA) при наличии — основной сценарий для сервера.

Запуск (внутри контейнера это ENTRYPOINT):
    python scripts/run_all.py --all      # вся матрица (deepvk + LaBSE + mE5)
    python scripts/run_all.py --main     # только основной метод (bge-m3 deepvk)
    python scripts/run_all.py --all --force
    python scripts/run_all.py --all --cpu
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    sys.stdout.reconfigure(encoding="utf-8")        # безопасно и идемпотентно
except Exception:
    pass

from src import config as C


def gpu_info() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"[GPU] {n} | VRAM {mem:.1f} GB | CUDA {torch.version.cuda}")
        else:
            print("[GPU] CUDA недоступна — расчёт на CPU (медленно)")
    except Exception as e:  # noqa: BLE001
        print(f"[GPU] torch не загрузился: {e}")


def stage(title: str):
    print("\n" + "=" * 70)
    print(f">>> {title}")
    print("=" * 70)
    return time.time()


def needed_indexes(main_only: bool):
    """Возвращает (dense_set, bm25_set) для запрошенного объёма."""
    dense, bm25 = set(), set()
    for cfg in C.EXPERIMENTS.values():
        if main_only and cfg["model"] != "USER-bge-m3":
            continue
        dense.add((cfg["chunking"], cfg["model"]))
        if cfg["retrieval"] == "hybrid":
            bm25.add((cfg["chunking"], cfg["lemmatize"]))
    return sorted(dense), sorted(bm25)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--all", action="store_true", help="вся матрица экспериментов")
    g.add_argument("--main", action="store_true", help="только основной метод (deepvk bge-m3)")
    ap.add_argument("--force", action="store_true", help="пересчитать всё заново")
    ap.add_argument("--cpu", action="store_true", help="форсировать CPU")
    ap.add_argument("--skip-dense", action="store_true",
                    help="не строить dense-эмбеддинги (только данные + BM25)")
    args = ap.parse_args()
    main_only = args.main and not args.all

    if args.cpu:
        os.environ["EMBED_DEVICE"] = "cpu"

    t_start = time.time()
    print(f"PROJECT_ROOT = {C.ROOT}")
    gpu_info()

    # --- 1. Парсинг ---
    t = stage("Этап 1/4: Парсинг .docx/RTF → corpus.jsonl")
    if args.force or not C.PROCESSED.joinpath("corpus.jsonl").exists():
        from src import parser
        parser.main()
    else:
        print("corpus.jsonl уже есть, пропуск (--force для пересчёта)")
    print(f"[время] {time.time()-t:.1f}s")

    # --- 2. Чанкинг ---
    t = stage("Этап 2/4: Чанкинг (4 стратегии)")
    from src import chunker
    records = chunker.load_corpus()
    for s in chunker.STRATEGIES:
        path = C.chunks_path(s)
        if args.force or not path.exists():
            chunker.run_strategy(s, records)
        else:
            print(f"  {s}: уже есть, пропуск")
    print(f"[время] {time.time()-t:.1f}s")

    dense_set, bm25_set = needed_indexes(main_only)
    print(f"\nК построению: BM25={len(bm25_set)}, Dense={len(dense_set)} "
          f"({'основной метод' if main_only else 'вся матрица'})")

    # --- 3. BM25 ---
    t = stage("Этап 3/4: BM25-индексы (sparse)")
    from src import indexer
    failures: list[str] = []
    for chunking, lemma in bm25_set:
        try:
            indexer.build_bm25(chunking, lemma, skip_existing=not args.force)
        except Exception as e:  # noqa: BLE001
            failures.append(f"bm25 {chunking}/{lemma}: {e}")
            print(f"  [ОШИБКА] bm25 {chunking}/{lemma}: {e}")
    print(f"[время] {time.time()-t:.1f}s")

    # --- 4. Dense (GPU) ---
    t = stage("Этап 4/4: Dense-эмбеддинги → .npz (dense)")
    if args.skip_dense:
        print("--skip-dense: пропуск dense-эмбеддингов")
    else:
        for chunking, model in dense_set:
            try:
                indexer.build_dense(chunking, model, skip_existing=not args.force)
            except Exception as e:  # noqa: BLE001
                failures.append(f"dense {chunking}/{model}: {e}")
                print(f"  [ОШИБКА] dense {chunking}/{model}: {e}")
    print(f"[время] {time.time()-t:.1f}s")

    print("\n" + "=" * 70)
    print(f"ГОТОВО. Общее время: {(time.time()-t_start)/60:.1f} мин")
    print(f"Артефакты: {C.DENSE_DIR}  и  {C.PROCESSED}")
    if failures:
        print(f"\n⚠️  Сбоев: {len(failures)} (остальное построено):")
        for f in failures:
            print(f"   - {f}")
        print("Повторный запуск достроит недостающее (готовое пропускается).")
    else:
        print("Все индексы построены без ошибок.")
    print("=" * 70)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
