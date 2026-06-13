# -*- coding: utf-8 -*-
"""
chunker.py — 4 стратегии разбиения корпуса на чанки.

  flat        (Baseline-1): весь текст, окно 700 симв., overlap 100
  paragraph   (Baseline-2): по абзацам (длинные дробятся, короткие склеиваются)
  structural  (Adapted-A/B/C): только мотивировочная часть, по предложениям (razdel)
  sac         (Adapted-D): structural + резюме документа в начале каждого чанка

Резюме для SAC берётся из поля 'summary' (генерируется sac_chunking.py через
DeepSeek). Если его нет — используется извлекающий fallback (первые предложения
мотивировочной части + исход дела), чтобы пайплайн работал без вызовов LLM.

Вход:  data/processed/corpus.jsonl
Выход: data/processed/chunks_{strategy}.jsonl

Запуск:
    python src/chunker.py --strategy all
    python src/chunker.py --strategy structural
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

from razdel import sentenize

try:
    sys.stdout.reconfigure(encoding="utf-8")        # безопасно и идемпотентно
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # чтобы работал `from src ...`
from src import config as C

CORPUS = C.CORPUS_PATH
OUT_DIR = C.PROCESSED

CHUNK_SIZE = 700        # символов ≈ 150 слов ≈ <512 токенов
OVERLAP = 100           # символов (для flat)
MIN_PARA = 120          # короче — склеиваем со следующим абзацем
MAX_CHUNK = 900         # жёсткий потолок длины чанка
OVERLAP_SENT_CHARS = 120  # бюджет нахлёста предложениями (structural/sac), симв.
STRATEGIES = ("flat", "paragraph", "structural", "sac")


# --------------------------------------------------------------------------- #
#  Метаданные чанка (только скаляры)
# --------------------------------------------------------------------------- #
def make_meta(rec: dict) -> dict:
    return {
        "doc_id": rec["doc_id"],
        "doc_type": rec["doc_type"],
        "category": rec.get("category", ""),
        "court": rec.get("court", ""),
        "date": rec.get("date", ""),
        "case_number": rec.get("case_number", ""),
        "outcome": rec.get("outcome", ""),
        "cited_laws": "; ".join(rec.get("cited_laws", [])),
        "source_file": rec.get("source_file", ""),
        "parsed": bool(rec.get("parsed", False)),
    }


def emit(doc_id: str, strategy: str, idx: int, text: str, meta: dict) -> dict:
    m = dict(meta)
    m["strategy"] = strategy
    m["chunk_index"] = idx
    return {
        "chunk_id": f"{doc_id}__{strategy}__{idx:04d}",
        "doc_id": doc_id,
        "doc_type": meta["doc_type"],
        "strategy": strategy,
        "text": text,
        "metadata": m,
    }


# --------------------------------------------------------------------------- #
#  Стратегии
# --------------------------------------------------------------------------- #
def split_window(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Скользящее окно по символам с переносом границы на пробел."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:  # сдвигаем конец к ближайшему пробелу влево
            sp = text.rfind(" ", start + size - overlap, end)
            if sp > start:
                end = sp
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_flat(rec: dict) -> list[str]:
    return split_window(rec["raw_text"], CHUNK_SIZE, OVERLAP)


def chunk_paragraph(rec: dict) -> list[str]:
    paras = [p.strip() for p in rec["raw_text"].split("\n") if p.strip()]
    out, buf = [], ""
    for p in paras:
        if len(p) > MAX_CHUNK:                       # слишком длинный абзац — дробим
            if buf:
                out.append(buf); buf = ""
            out.extend(split_window(p, CHUNK_SIZE, OVERLAP))
            continue
        buf = f"{buf}\n{p}".strip() if buf else p
        if len(buf) >= MIN_PARA:                     # накопили достаточно — фиксируем
            out.append(buf); buf = ""
    if buf:
        out.append(buf)
    return out


def _tail_overlap(sents: list[str], budget: int) -> list[str]:
    """Последние предложения, целиком укладывающиеся в бюджет символов (нахлёст).
    Если даже одно последнее предложение длиннее бюджета — нахлёста нет."""
    if budget <= 0 or not sents:
        return []
    kept, total = [], 0
    for s in reversed(sents):
        if total + len(s) > budget:
            break
        kept.insert(0, s)
        total += len(s) + 1
    if len(kept) >= len(sents):       # не повторять весь чанк целиком
        kept = kept[1:]
    return kept


def pack_sentences(text: str, size: int = CHUNK_SIZE,
                   overlap_chars: int = OVERLAP_SENT_CHARS) -> list[str]:
    """Группирует предложения razdel в чанки ~size символов с нахлёстом по символам."""
    sents = [s.text.strip() for s in sentenize(text) if s.text.strip()]
    if not sents:
        return []
    chunks, cur, cur_len = [], [], 0
    for s in sents:
        # одно сверхдлинное предложение — режем окном
        if len(s) > MAX_CHUNK:
            if cur:
                chunks.append(" ".join(cur)); cur, cur_len = [], 0
            chunks.extend(split_window(s, CHUNK_SIZE, OVERLAP))
            continue
        if cur_len + len(s) + 1 > size and cur:
            chunks.append(" ".join(cur))
            cur = _tail_overlap(cur, overlap_chars)        # нахлёст по бюджету символов
            cur_len = sum(len(x) + 1 for x in cur)
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_structural(rec: dict) -> list[str]:
    body = rec.get("motivational") or rec.get("raw_text", "")
    return pack_sentences(body, CHUNK_SIZE, OVERLAP_SENT_CHARS)


def fallback_summary(rec: dict) -> str:
    """Извлекающее резюме, если LLM-summary не сгенерировано."""
    body = rec.get("motivational") or rec.get("raw_text", "")
    first = [s.text.strip() for s in sentenize(body)][:2]
    lead = " ".join(first)[:400]
    outcome = rec.get("outcome", "")
    laws = "; ".join(rec.get("cited_laws", [])[:5])
    parts = []
    if outcome:
        parts.append(f"Исход: {outcome}.")
    if laws:
        parts.append(f"Нормы: {laws}.")
    if lead:
        parts.append(lead)
    return " ".join(parts).strip()


def chunk_sac(rec: dict) -> list[str]:
    summary = (rec.get("summary") or "").strip() or fallback_summary(rec)
    body_chunks = chunk_structural(rec)
    prefix = f"[Резюме дела] {summary}\n\n" if summary else ""
    return [prefix + c for c in body_chunks]


CHUNKERS = {
    "flat": chunk_flat,
    "paragraph": chunk_paragraph,
    "structural": chunk_structural,
    "sac": chunk_sac,
}


# --------------------------------------------------------------------------- #
#  Запуск
# --------------------------------------------------------------------------- #
def load_corpus() -> list[dict]:
    records = [json.loads(l) for l in CORPUS.open(encoding="utf-8")]
    # подмешать LLM-резюме для SAC (если сгенерированы) — иначе chunk_sac берёт fallback
    summaries_path = OUT_DIR / "summaries.jsonl"
    if summaries_path.exists():
        summ = {json.loads(l)["doc_id"]: json.loads(l)["summary"]
                for l in summaries_path.open(encoding="utf-8")}
        n = 0
        for r in records:
            if r["doc_id"] in summ:
                r["summary"] = summ[r["doc_id"]]
                n += 1
        print(f"[chunker] подмешано LLM-резюме: {n}/{len(records)}")
    return records


def _write_retry(path: Path, lines: list[str], attempts: int = 6) -> None:
    """Запись с ретраями (Windows иногда держит файл — антивирус/индексатор)."""
    import time as _t
    payload = "".join(lines)
    last = None
    for i in range(attempts):
        try:
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
            return
        except OSError as e:
            last = e
            _t.sleep(0.5 * (i + 1))
    raise last


def run_strategy(strategy: str, records: list[dict]) -> Path:
    fn = CHUNKERS[strategy]
    out_path = OUT_DIR / f"chunks_{strategy}.jsonl"
    n_chunks, lengths, lines = 0, [], []
    for rec in records:
        meta = make_meta(rec)
        for idx, text in enumerate(fn(rec)):
            if not text.strip():
                continue
            lines.append(json.dumps(emit(rec["doc_id"], strategy, idx, text, meta),
                                    ensure_ascii=False) + "\n")
            n_chunks += 1
            lengths.append(len(text))
    _write_retry(out_path, lines)
    avg = sum(lengths) // len(lengths) if lengths else 0
    print(f"  {strategy:11s}: {n_chunks:6d} чанков | "
          f"ср.длина {avg} симв | {n_chunks / len(records):.1f} чанков/док "
          f"→ {out_path.name}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="all",
                    choices=("all", *STRATEGIES))
    args = ap.parse_args()
    records = load_corpus()
    print(f"Загружено документов: {len(records)}")
    targets = STRATEGIES if args.strategy == "all" else (args.strategy,)
    for s in targets:
        run_strategy(s, records)


if __name__ == "__main__":
    main()
