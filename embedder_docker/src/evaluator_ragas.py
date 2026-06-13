# -*- coding: utf-8 -*-
"""
evaluator_ragas.py — end-to-end оценка RAG в стиле RAGAS (Es et al., 2024).

Метрики (LLM-судья = DeepSeek V4 Flash через OpenRouter):
  Faithfulness      — доля утверждений ответа, подтверждённых контекстом
  Answer Relevancy  — насколько ответ прямо и полно отвечает на вопрос
  Context Precision — релевантность фрагментов контекста с учётом ранга (avg precision)
  Context Recall    — доля утверждений эталона, покрытых контекстом

Библиотека ragas не используется намеренно (тянет sklearn, заблокированный
политикой Windows); метрики реализованы по оригинальной методологии.

Вход:  data/eval/rag_answers.jsonl (из generator.py)
Выход: results/ragas_metrics.csv

Запуск:
    python embedder_docker/src/evaluator_ragas.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from src import config as C


def load_client():
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env")
    from openai import OpenAI
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY не задан (.env).")
    return OpenAI(base_url=C.OPENROUTER_BASE_URL, api_key=key)


def judge_json(client, prompt: str, max_retries: int = 4) -> dict | None:
    """Вызов судьи, ожидающий JSON-ответ."""
    for attempt in range(max_retries):
        try:
            r = client.chat.completions.create(
                model=C.JUDGE_MODEL,
                messages=[{"role": "system",
                           "content": "Ты строгий оценщик. Отвечай ТОЛЬКО валидным JSON, без пояснений."},
                          {"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=1200)
            txt = r.choices[0].message.content.strip()
            txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.MULTILINE).strip()
            m = re.search(r"\{.*\}", txt, re.DOTALL)
            return json.loads(m.group(0) if m else txt)
        except Exception as e:  # noqa: BLE001
            if attempt == max_retries - 1:
                print(f"    [judge] не удалось: {e}")
                return None
            time.sleep(2 ** attempt)
    return None


def _ctx_block(contexts: list[str]) -> str:
    return "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))


# --------------------------------------------------------------------------- #
#  Метрики
# --------------------------------------------------------------------------- #
def m_faithfulness(client, answer: str, contexts: list[str]) -> float | None:
    p = (f"КОНТЕКСТ:\n{_ctx_block(contexts)}\n\nОТВЕТ:\n{answer}\n\n"
         "Разбей ОТВЕТ на отдельные фактические утверждения. Для каждого укажи, "
         "следует ли оно ИЗ КОНТЕКСТА (1) или нет (0). "
         'JSON: {"statements":[{"s":"...","supported":0|1}]}')
    d = judge_json(client, p)
    if not d:
        return None
    st = d.get("statements", [])
    if not st:                       # нет утверждений (напр. «недостаточно сведений») → не галлюцинирует
        return 1.0
    return sum(int(x.get("supported", 0)) for x in st) / len(st)


def m_answer_relevancy(client, question: str, answer: str) -> float | None:
    p = (f"ВОПРОС:\n{question}\n\nОТВЕТ:\n{answer}\n\n"
         "Оцени, насколько ОТВЕТ прямо, по существу и полно отвечает на ВОПРОС. "
         "0 — не отвечает/уходит от темы/«недостаточно данных»; 1 — полностью отвечает. "
         'JSON: {"relevancy": <число 0..1>}')
    d = judge_json(client, p)
    if not d:
        return None
    try:
        return max(0.0, min(1.0, float(d.get("relevancy"))))
    except (TypeError, ValueError):
        return None


def m_context_precision(client, question: str, ground_truth: str,
                        contexts: list[str]) -> float | None:
    p = (f"ВОПРОС:\n{question}\n\nЭТАЛОННЫЙ ОТВЕТ:\n{ground_truth}\n\n"
         f"ФРАГМЕНТЫ КОНТЕКСТА:\n{_ctx_block(contexts)}\n\n"
         "Для каждого фрагмента (по порядку) укажи 1, если он полезен для ответа на "
         "вопрос, иначе 0. "
         'JSON: {"useful":[0|1, ...]}  (длина = числу фрагментов)')
    d = judge_json(client, p)
    if not d:
        return None
    useful = [int(bool(x)) for x in (d.get("useful") or [])][:len(contexts)]
    if not useful or sum(useful) == 0:
        return 0.0
    # средняя точность с учётом ранга (RAGAS context precision)
    hits, ap = 0, 0.0
    for k, rel in enumerate(useful, 1):
        if rel:
            hits += 1
            ap += hits / k
    return ap / sum(useful)


def m_context_recall(client, ground_truth: str, contexts: list[str]) -> float | None:
    p = (f"КОНТЕКСТ:\n{_ctx_block(contexts)}\n\nЭТАЛОННЫЙ ОТВЕТ:\n{ground_truth}\n\n"
         "Разбей ЭТАЛОННЫЙ ОТВЕТ на утверждения. Для каждого укажи, можно ли его "
         "вывести ИЗ КОНТЕКСТА (1) или нет (0). "
         'JSON: {"statements":[{"s":"...","supported":0|1}]}')
    d = judge_json(client, p)
    if not d:
        return None
    st = d.get("statements", [])
    if not st:
        return None
    return sum(int(x.get("supported", 0)) for x in st) / len(st)


METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default=str(C.EVAL_DIR / "rag_answers.jsonl"))
    ap.add_argument("--n", type=int, default=0, help="ограничить число примеров (0=все)")
    ap.add_argument("--out", default="", help="имя CSV (по умолчанию ragas_metrics.csv)")
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.answers).open(encoding="utf-8")]
    if args.n:
        recs = recs[:args.n]
    print(f"RAGAS-оценка: {len(recs)} примеров | судья {C.JUDGE_MODEL}\n")
    client = load_client()

    per = {m: [] for m in METRICS}
    by_type = defaultdict(lambda: {m: [] for m in METRICS})
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def process(r):
        q, a, gt, ctx = r["question"], r["answer"], r.get("ground_truth", ""), r["contexts"]
        vals = {
            "faithfulness": m_faithfulness(client, a, ctx),
            "answer_relevancy": m_answer_relevancy(client, q, a),
            "context_precision": m_context_precision(client, q, gt, ctx),
            "context_recall": m_context_recall(client, gt, ctx) if gt else None,
        }
        return r.get("question_type", "—"), vals

    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:   # примеры параллельно (API)
        for fut in as_completed([ex.submit(process, r) for r in recs]):
            qtype, vals = fut.result()
            for m, v in vals.items():
                if v is not None:
                    per[m].append(v)
                    by_type[qtype][m].append(v)
            done += 1
            if done % 10 == 0 or done == len(recs):
                print(f"  {done}/{len(recs)} ({time.time()-t0:.0f}s)")

    def avg(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n" + "=" * 64)
    print(f"{'Метрика':<20}{'Среднее':>10}{'n':>6}")
    print("-" * 64)
    for m in METRICS:
        print(f"{m:<20}{avg(per[m]):>10.3f}{len(per[m]):>6}")
    print("=" * 64)

    print("\nПо типам вопросов:")
    print(f"{'тип':<20}" + "".join(f"{m[:11]:>13}" for m in METRICS))
    for t in sorted(by_type):
        print(f"{t:<20}" + "".join(f"{avg(by_type[t][m]):>13.3f}" for m in METRICS))

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / (args.out or "ragas_metrics.csv")
    with out.open("w", encoding="utf-8") as f:
        f.write("metric,mean,n\n")
        for m in METRICS:
            f.write(f"{m},{avg(per[m]):.4f},{len(per[m])}\n")
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()
