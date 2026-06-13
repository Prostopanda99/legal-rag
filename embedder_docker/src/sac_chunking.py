# -*- coding: utf-8 -*-
"""
sac_chunking.py — генерация резюме документов для SAC (Reuter et al., 2025).

Для каждого документа корпуса DeepSeek генерирует краткое резюме (предмет спора,
ключевые обстоятельства, нормы, исход). Резюме пишутся в summaries.jsonl
ИНКРЕМЕНТАЛЬНО — запуск резюмируемый (уже готовые документы пропускаются).

Затем `chunker.py --strategy sac` подхватывает эти резюме (вместо извлекающего
fallback) и ставит их в начало каждого чанка → «настоящий» SAC.

Запуск:
    python embedder_docker/src/sac_chunking.py            # все документы
    python embedder_docker/src/sac_chunking.py --limit 20 # первые 20 (тест)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from src import config as C

SYSTEM = ("Ты — юрист. Кратко (3–5 предложений) резюмируй судебный документ: "
          "предмет спора, ключевые обстоятельства, применённые нормы и исход. "
          "Без вводных слов, только суть. Не выдумывай факты.")

MAX_INPUT_CHARS = 6000


def load_client():
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env")
    from openai import OpenAI
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY не задан (.env).")
    return OpenAI(base_url=C.OPENROUTER_BASE_URL, api_key=key)


def build_input(rec: dict) -> str:
    if rec["doc_type"] == "plenum":
        head = rec.get("plenum_topic", "")
        return (f"Постановление Пленума ВС РФ {rec.get('plenum_date','')}. "
                f"Тема: {head}\n\n{rec['raw_text'][:MAX_INPUT_CHARS]}")
    desc = rec.get("descriptive", "")[:2500]
    motiv = rec.get("motivational", "")[:3000]
    laws = "; ".join(rec.get("cited_laws", [])[:8])
    return (f"[Категория]: {rec.get('category','')}\n"
            f"[Исход]: {rec.get('outcome','')}\n"
            f"[Нормы]: {laws}\n"
            f"[Описательная]: {desc}\n"
            f"[Мотивировочная]: {motiv}")[:MAX_INPUT_CHARS + 1000]


def summarize(client, text: str, max_retries: int = 4) -> str:
    for attempt in range(max_retries):
        try:
            r = client.chat.completions.create(
                model=C.GEN_MODEL,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": text}],
                temperature=0.0, max_tokens=320)
            return r.choices[0].message.content.strip()
        except Exception as e:  # noqa: BLE001
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="ограничить число док-в (0=все)")
    args = ap.parse_args()

    corpus = [json.loads(l) for l in C.CORPUS_PATH.open(encoding="utf-8")]
    if args.limit:
        corpus = corpus[:args.limit]

    done: dict[str, str] = {}
    if C.SUMMARIES_PATH.exists():
        for l in C.SUMMARIES_PATH.open(encoding="utf-8"):
            d = json.loads(l)
            done[d["doc_id"]] = d["summary"]
    todo = [r for r in corpus if r["doc_id"] not in done]
    print(f"Документов: {len(corpus)} | уже есть резюме: {len(done)} | к генерации: {len(todo)}")
    if not todo:
        print("Все резюме уже сгенерированы.")
        return

    client = load_client()
    C.SUMMARIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def work(rec):
        return rec["doc_id"], summarize(client, build_input(rec))

    t0, n_err, n_ok = time.time(), 0, 0
    workers = int(os.environ.get("SAC_WORKERS", "6"))
    with C.SUMMARIES_PATH.open("a", encoding="utf-8") as f, \
            ThreadPoolExecutor(max_workers=workers) as ex:   # параллельно, запись по готовности
        futures = [ex.submit(work, rec) for rec in todo]
        for fut in as_completed(futures):
            try:
                doc_id, summary = fut.result()
            except Exception as e:  # noqa: BLE001
                n_err += 1
                continue
            f.write(json.dumps({"doc_id": doc_id, "summary": summary},
                               ensure_ascii=False) + "\n")
            f.flush()
            n_ok += 1
            if n_ok % 20 == 0 or n_ok == len(todo):
                print(f"  {n_ok}/{len(todo)} ({time.time()-t0:.0f}s)")

    print(f"\nГотово. Резюме: {len(done) + n_ok} | ошибок: {n_err} → {C.SUMMARIES_PATH}")


if __name__ == "__main__":
    main()
