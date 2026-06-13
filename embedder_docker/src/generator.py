# -*- coding: utf-8 -*-
"""
generator.py — генерация ответов RAG (retrieval + DeepSeek через OpenRouter).

Для выборки вопросов из QA-датасета: извлекает топ-K чанков основным ретривером
(Adapted-C), формирует контекст и просит DeepSeek V3.2 ответить СТРОГО по контексту.
Результат (вопрос, контексты, ответ, эталон) сохраняется для оценки RAGAS.

Запуск:
    python embedder_docker/src/generator.py                 # 50 примеров (EVAL_SAMPLE)
    python embedder_docker/src/generator.py --n 10 --exp Adapted-C
"""
from __future__ import annotations

import argparse
import json
import os
import random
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

SYSTEM_PROMPT = (
    "Ты — юридический ассистент по трудовому праву РФ. Отвечай на вопрос, опираясь "
    "ИСКЛЮЧИТЕЛЬНО на приведённые фрагменты судебных решений и постановлений Пленума. "
    "Если в контексте нет ответа — прямо напиши, что в предоставленных материалах "
    "сведений недостаточно. Не выдумывай факты и нормы. Отвечай кратко и по существу, "
    "ссылаясь на статьи, если они есть в контексте."
)


def load_client():
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env")
    from openai import OpenAI
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY не задан (.env).")
    return OpenAI(base_url=C.OPENROUTER_BASE_URL, api_key=key)


def build_context(hits) -> tuple[str, list[str]]:
    parts, ctxs = [], []
    for i, h in enumerate(hits, 1):
        tag = "Пленум ВС РФ" if h.doc_type == "plenum" else \
            f"{h.metadata.get('court', 'суд')}, {h.metadata.get('date', '')}"
        text = " ".join(h.text.split())
        parts.append(f"[Фрагмент {i} — {tag}]\n{text}")
        ctxs.append(text)
    return "\n\n".join(parts), ctxs


def generate(client, model: str, question: str, context: str,
             max_retries: int = 4) -> str:
    user = (f"Вопрос: {question}\n\nФрагменты судебной практики:\n{context}\n\n"
            f"Ответ (только по фрагментам):")
    for attempt in range(max_retries):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user}],
                temperature=0.0, max_tokens=600)
            return r.choices[0].message.content.strip()
        except Exception as e:  # noqa: BLE001
            wait = 2 ** attempt
            print(f"  [gen] ошибка ({e}); повтор через {wait}s")
            time.sleep(wait)
    raise RuntimeError("Генерация: исчерпаны попытки")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=C.EVAL_SAMPLE)
    ap.add_argument("--exp", default=C.MAIN_EXP)
    ap.add_argument("--top_k", type=int, default=C.RAG_TOP_K)
    ap.add_argument("--model", default=C.GEN_MODEL)
    args = ap.parse_args()

    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = C.EVAL_DIR / f"rag_answers_{args.exp}.jsonl"
    if out_path.exists():                      # резюмируемо по конфигурациям
        print(f"[{args.exp}] уже есть ({out_path.name}), пропуск")
        return

    qa = [json.loads(l) for l in C.QA_PATH.open(encoding="utf-8")]
    random.seed(C.SEED)
    sample = random.sample(qa, min(args.n, len(qa)))
    print(f"Генерация: {len(sample)} вопросов | ретривер {args.exp} | модель {args.model}")

    client = load_client()
    r = Retriever.from_experiment(args.exp)

    # фаза 1 — извлечение контекста (CPU, последовательно)
    t0 = time.time()
    prepared = []
    for q in sample:
        hits = r.search(q["question"], top_k=args.top_k)
        context, ctxs = build_context(hits)
        prepared.append((q, context, ctxs, hits))
    print(f"  retrieval готов за {time.time()-t0:.0f}s, генерация …")

    # фаза 2 — генерация ответов (API, параллельно)
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def work(item):
        q, context, ctxs, hits = item
        answer = generate(client, args.model, q["question"], context)
        return {
            "question_id": q.get("question_id"), "question": q["question"],
            "ground_truth": q.get("ground_truth", ""), "answer": answer,
            "contexts": ctxs, "retrieved_doc_ids": [h.doc_id for h in hits],
            "relevant_doc_ids": q.get("relevant_doc_ids", []),
            "question_type": q.get("question_type", ""), "config": args.exp,
        }

    records = [None] * len(prepared)
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(work, it): k for k, it in enumerate(prepared)}
        for fut in as_completed(futs):
            records[futs[fut]] = fut.result()
            done += 1
            if done % 10 == 0 or done == len(prepared):
                print(f"  {done}/{len(prepared)} ({time.time()-t0:.0f}s)")

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Сохранено: {out_path} ({len(records)} ответов)")


if __name__ == "__main__":
    main()
