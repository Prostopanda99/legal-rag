"""
Bootstrap-доверительные интервалы и проверка статистической значимости
различий между конфигурациями retrieval.

Назначение:
  - оценить 95% доверительные интервалы для Recall@k и MRR каждой конфигурации;
  - проверить значимость попарных приростов (paired bootstrap): вклад
    лемматизации (Г2), гибридного RRF (Г3), LLM-резюме SAC (Г4).

Входные данные:
  per_query_results.json — словарь {config_name: [rank_1, ..., rank_270]},
  где rank_i — позиция золотого документа для i-го вопроса (1, 2, 3, ...;
  0 или None, если документ не попал в top-k).

  Файл формируется из результатов retrieval: для каждого вопроса сохраняется
  ранг золотого документа в списке извлечённых документов (см. load_per_query
  и пример ниже).

Запуск:
  python bootstrap_significance.py
"""

import json
import numpy as np
from pathlib import Path

# ── Параметры ──────────────────────────────────────────────────────────────
N_BOOTSTRAP = 10_000
SEED = 42
K_VALUES = [1, 5, 10]
CONFIDENCE = 0.95

# Какие пары сравнить на значимость прироста
PAIRS_TO_TEST = [
    ('adapted_b', 'adapted_c'),   # вклад лемматизации (Г2)
    ('adapted_a', 'adapted_b'),   # вклад гибридного RRF (Г3)
    ('sac_nollm', 'sac_llm'),     # вклад LLM-резюме SAC (Г4) — одна модель (base bge-m3)
]


def recall_at_k(ranks, k):
    """Доля вопросов, где золотой документ попал в top-k."""
    ranks = np.asarray(ranks)
    hits = (ranks >= 1) & (ranks <= k)
    return hits.mean()


def mrr(ranks):
    """Mean Reciprocal Rank. rank=0/None → вклад 0."""
    ranks = np.asarray(ranks, dtype=float)
    safe = np.where(ranks >= 1, ranks, np.inf)   # 0/None → inf, чтобы 1/inf = 0 без предупреждения
    rr = 1.0 / safe
    return rr.mean()


def bootstrap_metric(ranks, metric_fn, n_boot=N_BOOTSTRAP, seed=SEED):
    """Bootstrap-распределение метрики. Возвращает (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    ranks = np.asarray(ranks)
    n = len(ranks)
    point = metric_fn(ranks)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)            # ресэмплинг с возвращением
        boot[b] = metric_fn(ranks[idx])
    alpha = (1 - CONFIDENCE) / 2
    lo = np.percentile(boot, 100 * alpha)
    hi = np.percentile(boot, 100 * (1 - alpha))
    return point, lo, hi


def paired_bootstrap_diff(ranks_a, ranks_b, metric_fn, n_boot=N_BOOTSTRAP, seed=SEED):
    """
    Paired bootstrap для разницы метрик (B - A) на ОДНИХ И ТЕХ ЖЕ вопросах.
    Возвращает (diff_point, lo, hi, p_value).
    p_value — доля бутстрэп-итераций, где разница меняет знак (двусторонняя).
    """
    rng = np.random.default_rng(seed)
    ranks_a = np.asarray(ranks_a)
    ranks_b = np.asarray(ranks_b)
    assert len(ranks_a) == len(ranks_b), "Конфигурации должны оцениваться на одних вопросах"
    n = len(ranks_a)
    diff_point = metric_fn(ranks_b) - metric_fn(ranks_a)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[i] = metric_fn(ranks_b[idx]) - metric_fn(ranks_a[idx])
    alpha = (1 - CONFIDENCE) / 2
    lo = np.percentile(boot, 100 * alpha)
    hi = np.percentile(boot, 100 * (1 - alpha))
    # двусторонний p: доля итераций по «неправильную» сторону от нуля
    if diff_point >= 0:
        p = 2 * np.mean(boot <= 0)
    else:
        p = 2 * np.mean(boot >= 0)
    p = min(p, 1.0)
    return diff_point, lo, hi, p


# ── Формирование per_query_results.json ──────────────────────────────────────
# Ожидается файл per_query_results.json:
#   {"baseline_1": [12, 0, 3, 1, ...], "adapted_c": [1, 2, 0, ...], ...}
#
# Ранги собираются на этапе оценки retrieval: в цикле по вопросам сохраняется
# позиция золотого документа в списке извлечённых:
#
#   ranks = []
#   for qa in qa_data:
#       retrieved = retriever.retrieve(qa["question"], top_k=10)   # список doc_id
#       gold = qa["relevant_doc_ids"][0]
#       rank = retrieved.index(gold) + 1 if gold in retrieved else 0
#       ranks.append(rank)
#   all_ranks[config_name] = ranks
#   json.dump(all_ranks, open("per_query_results.json", "w"))

def load_per_query():
    path = Path("per_query_results.json")
    if not path.exists():
        raise FileNotFoundError(
            "Не найден per_query_results.json. См. комментарий в начале скрипта — "
            "нужно сохранить ранги золотого документа по каждому вопросу."
        )
    return json.load(open(path, encoding="utf-8"))


def main():
    data = load_per_query()
    print(f"Загружено конфигураций: {len(data)}")
    print(f"Вопросов на конфигурацию: {len(next(iter(data.values())))}\n")

    # ── 1. Доверительные интервалы по каждой конфигурации ──
    print("=" * 78)
    print("95% ДОВЕРИТЕЛЬНЫЕ ИНТЕРВАЛЫ (bootstrap, 10 000 итераций)")
    print("=" * 78)
    header = f"{'Конфигурация':<16}" + "".join(f"  Recall@{k:<14}" for k in K_VALUES) + f"  {'MRR':<16}"
    print(header)
    results = {}
    for cfg, ranks in data.items():
        row = {}
        cells = []
        for k in K_VALUES:
            pt, lo, hi = bootstrap_metric(ranks, lambda r: recall_at_k(r, k))
            row[f"recall@{k}"] = (pt, lo, hi)
            cells.append(f"{pt:.3f} [{lo:.3f};{hi:.3f}]")
        pt, lo, hi = bootstrap_metric(ranks, mrr)
        row["mrr"] = (pt, lo, hi)
        cells.append(f"{pt:.3f} [{lo:.3f};{hi:.3f}]")
        results[cfg] = row
        print(f"{cfg:<16}" + "  ".join(f"{c:<20}" for c in cells))

    # ── 2. Значимость попарных различий ──
    print("\n" + "=" * 78)
    print("ПОПАРНАЯ ЗНАЧИМОСТЬ (paired bootstrap, разница MRR)")
    print("=" * 78)
    for a, b in PAIRS_TO_TEST:
        if a not in data or b not in data:
            print(f"⚠ Пропуск {a} vs {b}: нет данных")
            continue
        diff, lo, hi, p = paired_bootstrap_diff(data[a], data[b], mrr)
        sig = "ЗНАЧИМО" if (lo > 0 or hi < 0) else "НЕ значимо"
        print(f"\n{b} − {a}:")
        print(f"  ΔMRR = {diff:+.4f}  (95% CI: [{lo:+.4f}; {hi:+.4f}])")
        print(f"  p-value ≈ {p:.4f}  →  {sig}")
        if lo <= 0 <= hi:
            print(f"  ВЫВОД: интервал включает 0 — различие может быть случайным.")
        else:
            print(f"  ВЫВОД: интервал не включает 0 — различие статистически значимо.")

    # ── 3. Сохранение ──
    out = {
        "confidence_intervals": {
            cfg: {m: {"point": v[0], "ci_low": v[1], "ci_high": v[2]}
                  for m, v in row.items()}
            for cfg, row in results.items()
        }
    }
    Path("bootstrap_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n✓ Результаты сохранены → bootstrap_results.json")


if __name__ == "__main__":
    main()
