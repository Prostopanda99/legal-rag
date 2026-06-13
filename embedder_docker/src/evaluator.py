# -*- coding: utf-8 -*-
"""
evaluator.py — оценка качества retrieval по QA-датасету.

Метрики (на уровне ДОКУМЕНТОВ): Recall@1, Recall@5, Recall@10, MRR@10.
Чанки ранжируются ретривером, затем сводятся к документам (по первому вхождению
doc_id). Запрос «попал», если золотой документ (relevant_doc_ids) в топ-k.

Считается по каждому эксперименту и в разрезе типов вопросов. Результат — таблица
в results/retrieval_metrics.csv.

Запуск:
    python embedder_docker/src/evaluator.py                       # Adapted-* (модель кэширована)
    python embedder_docker/src/evaluator.py --configs all         # все 6 (скачает LaBSE/mE5)
    python embedder_docker/src/evaluator.py --configs Adapted-C,Adapted-D
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from src import config as C
from src.retriever import Retriever

K_LIST = (1, 5, 10)
DEFAULT_CONFIGS = ["Adapted-A", "Adapted-B", "Adapted-C", "Adapted-D"]


def load_qa(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def doc_ranking(hits) -> list[str]:
    """Ранжированный список уникальных doc_id (по первому вхождению чанка)."""
    seen: list[str] = []
    for h in hits:
        if h.doc_id not in seen:
            seen.append(h.doc_id)
    return seen


def eval_config(cfg_name: str, qa: list[dict], chunk_pool: int = 50) -> dict:
    r = Retriever.from_experiment(cfg_name)
    n = len(qa)
    agg = {f"Recall@{k}": 0.0 for k in K_LIST}
    agg["MRR"] = 0.0
    by_type: dict[str, dict] = {}

    t0 = time.time()
    for q in qa:
        gold = set(q["relevant_doc_ids"])
        qtype = q.get("question_type", "—")
        hits = r.search(q["question"], top_k=chunk_pool)
        docs = doc_ranking(hits)
        rank = next((i + 1 for i, d in enumerate(docs) if d in gold), None)

        bt = by_type.setdefault(qtype, {**{f"Recall@{k}": 0.0 for k in K_LIST},
                                        "MRR": 0.0, "n": 0})
        bt["n"] += 1
        if rank:
            agg["MRR"] += 1.0 / rank
            bt["MRR"] += 1.0 / rank
        for k in K_LIST:
            hit = any(d in gold for d in docs[:k])
            agg[f"Recall@{k}"] += hit
            bt[f"Recall@{k}"] += hit

    for k in K_LIST:
        agg[f"Recall@{k}"] /= n
    agg["MRR"] /= n
    for bt in by_type.values():
        m = bt["n"]
        for k in K_LIST:
            bt[f"Recall@{k}"] /= m
        bt["MRR"] /= m
    agg["_by_type"] = by_type
    agg["_sec"] = time.time() - t0
    print(f"  [{cfg_name}] готово за {agg['_sec']:.0f}s | "
          f"R@1={agg['Recall@1']:.3f} R@5={agg['Recall@5']:.3f} "
          f"R@10={agg['Recall@10']:.3f} MRR={agg['MRR']:.3f}")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(DEFAULT_CONFIGS),
                    help="'all' или список через запятую")
    ap.add_argument("--qa", default=str(C.QA_PATH))
    ap.add_argument("--chunk_pool", type=int, default=50)
    args = ap.parse_args()

    configs = list(C.EXPERIMENTS) if args.configs == "all" else \
        [c.strip() for c in args.configs.split(",")]
    qa = load_qa(Path(args.qa))
    print(f"QA: {len(qa)} вопросов | конфигов: {len(configs)}\n")

    rows = {}
    for cfg in configs:
        rows[cfg] = eval_config(cfg, qa, args.chunk_pool)

    # --- сводная таблица ---
    cols = [f"Recall@{k}" for k in K_LIST] + ["MRR"]
    print("\n" + "=" * 72)
    print(f"{'Конфигурация':<14} " + " ".join(f"{c:>9}" for c in cols))
    print("-" * 72)
    for cfg in configs:
        print(f"{cfg:<14} " + " ".join(f"{rows[cfg][c]:>9.3f}" for c in cols))
    print("=" * 72)

    # --- по типам вопросов ---
    print("\nПо типам вопросов (Recall@10):")
    types = sorted({t for cfg in configs for t in rows[cfg]["_by_type"]})
    print(f"{'Конфигурация':<14} " + " ".join(f"{t[:11]:>13}" for t in types))
    for cfg in configs:
        cells = []
        for t in types:
            bt = rows[cfg]["_by_type"].get(t)
            cells.append(f"{bt['Recall@10']:>13.3f}" if bt else f"{'—':>13}")
        print(f"{cfg:<14} " + " ".join(cells))

    # --- CSV (с слиянием: обновляем только посчитанные конфиги) ---
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / "retrieval_metrics.csv"
    merged: dict[str, str] = {}
    if out.exists():                                  # сохранить ранее посчитанные строки
        lines = out.read_text(encoding="utf-8").splitlines()
        for ln in lines[1:]:
            if ln.strip():
                merged[ln.split(",")[0]] = ln
    for cfg in configs:                               # обновить/добавить текущие
        merged[cfg] = cfg + "," + ",".join(f"{rows[cfg][c]:.4f}" for c in cols) \
            + f",{rows[cfg]['_sec']:.0f}"
    order = [c for c in C.EXPERIMENTS if c in merged] + \
            [c for c in merged if c not in C.EXPERIMENTS]
    with out.open("w", encoding="utf-8") as f:
        f.write("config," + ",".join(cols) + ",seconds\n")
        for cfg in order:
            f.write(merged[cfg] + "\n")
    print(f"\nСохранено (слито): {out}")


if __name__ == "__main__":
    main()
