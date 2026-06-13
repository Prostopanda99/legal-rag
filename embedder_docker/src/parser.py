# -*- coding: utf-8 -*-
"""
parser.py — парсинг судебных актов (.docx/RTF) в corpus.jsonl.

Решения sudact.ru сохранены как RTF с расширением .docx (cp1251).
Постановления Пленума — настоящие DOCX (OOXML). Формат определяется
по сигнатуре файла, поэтому парсер работает с обоими типами прозрачно.

Каждое решение делится на три части по маркерам-абзацам:
  Описательная   : до «УСТАНОВИЛ»
  Мотивировочная : «УСТАНОВИЛ» … «РЕШИЛ»   ← индексируется в RAG
  Резолютивная   : после «РЕШИЛ»            ← в метаданных

Маркеры распознаются с учётом разрядки («У С Т А Н О В И Л»).
Если маркеры не найдены → весь текст идёт в мотивировочную часть, parsed=False.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

from striprtf.striprtf import rtf_to_text

try:
    sys.stdout.reconfigure(encoding="utf-8")        # безопасно и идемпотентно
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # чтобы работал `from src ...`
from src import config as C

DECISION_SOURCES = C.DECISION_SOURCES
PLENUMS_DIR = C.PLENUMS_DIR
OUT_PATH = C.CORPUS_PATH

MONTHS = ("января|февраля|марта|апреля|мая|июня|июля|"
          "августа|сентября|октября|ноября|декабря")

# Маркеры границ частей (нормализованная форма без пробелов/разрядки).
SET_MARKERS = {"УСТАНОВИЛ", "УСТАНОВИЛА"}
RES_MARKERS = {"РЕШИЛ", "РЕШИЛА", "ОПРЕДЕЛИЛ", "ОПРЕДЕЛИЛА",
               "ПОСТАНОВИЛ", "ПОСТАНОВИЛА"}


# --------------------------------------------------------------------------- #
#  Чтение файлов
# --------------------------------------------------------------------------- #
def read_document(path: Path) -> str:
    """Возвращает чистый текст из RTF или DOCX (определяется по сигнатуре)."""
    head = path.read_bytes()[:4]
    if head[:1] == b"{":  # {\rtf — RTF
        raw = path.read_text(encoding="cp1251", errors="ignore")
        return rtf_to_text(raw, errors="ignore")
    if head[:2] == b"PK":  # zip — настоящий DOCX
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    # запасной вариант
    return path.read_text(encoding="utf-8", errors="ignore")


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n") if p.strip()]


# --------------------------------------------------------------------------- #
#  Разбиение на части
# --------------------------------------------------------------------------- #
def _norm_marker(line: str) -> str:
    """Нормализует строку-кандидат в маркер: убирает пробелы/разрядку, оставляет А-Я."""
    up = line.upper()
    letters = re.sub(r"[^А-ЯЁ]", "", up)
    return letters


def find_marker_idx(paras: list[str], markers: set[str], start: int = 0) -> int:
    """Индекс абзаца-маркера (короткая строка == маркер). -1 если нет."""
    for i in range(start, len(paras)):
        line = paras[i]
        if len(line) > 40:  # маркер — короткий заголовок
            continue
        if _norm_marker(line) in markers:
            return i
    return -1


def split_three_parts(paras: list[str]) -> tuple[str, str, str, bool]:
    """→ (descriptive, motivational, operative, parsed)."""
    i_set = find_marker_idx(paras, SET_MARKERS)
    i_res = find_marker_idx(paras, RES_MARKERS, start=i_set + 1 if i_set >= 0 else 0)

    if i_set >= 0 and i_res > i_set:
        descriptive = "\n".join(paras[:i_set])
        motivational = "\n".join(paras[i_set + 1:i_res])
        operative = "\n".join(paras[i_res + 1:])
        return descriptive, motivational, operative, True

    if i_set >= 0:  # есть УСТАНОВИЛ, нет РЕШИЛ
        descriptive = "\n".join(paras[:i_set])
        motivational = "\n".join(paras[i_set + 1:])
        return descriptive, motivational, "", False

    if i_res > 0:  # есть РЕШИЛ, нет УСТАНОВИЛ — отделяем резолютивную
        descriptive = "\n".join(paras[:min(6, i_res)])
        motivational = "\n".join(paras[:i_res])
        operative = "\n".join(paras[i_res + 1:])
        return descriptive, motivational, operative, False

    # маркеров нет — весь текст в мотивировочную
    return "", "\n".join(paras), "", False


# --------------------------------------------------------------------------- #
#  Извлечение метаданных
# --------------------------------------------------------------------------- #
def extract_case_number(text: str, filename: str) -> str:
    m = re.search(r"(?:Дело|Производство)\s*(?:\(УИД\))?\s*№\s*([0-9А-Яа-я\-/]+)", text)
    if m:
        return m.group(1).strip(" .")
    m = re.search(r"по делу № ([0-9А-Яа-я\-_/]+)", filename)
    return m.group(1).replace("_", "/").strip() if m else ""


def extract_date(text: str) -> str:
    m = re.search(rf"(\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}})\s*года", text[:1500])
    if m:
        return m.group(1)
    m = re.search(rf"(\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}})", text[:1500])
    return m.group(1) if m else ""


_COURT_TYPES = (r"районный|городской|областной|краевой|верховный|мировой|"
                r"гарнизонный|межрайонный|окружной|апелляционный|кассационный")
_COURT_CUT = re.compile(r"\s+(?:в\s+составе|под\s+председательством|при\s+секретаре|"
                        r"в\s+лице|рассмотрев)")


def extract_court(text: str) -> str:
    for line in split_paragraphs(text)[:14]:
        if re.search(rf"(?:{_COURT_TYPES})\s+суд", line, re.IGNORECASE):
            court = _COURT_CUT.split(line)[0]
            court = re.sub(r"\s+", " ", court).strip(" ,.")
            if 5 < len(court) < 120:
                return court
    return ""


def extract_cited_laws(text: str) -> list[str]:
    codes = r"(?:ТК|ГК|ГПК|УК|УПК|КоАП|НК|СК|ЖК|ТрК)\s*РФ"
    pat = re.compile(rf"(?:ст\.?|стат(?:ья|ьи|ьей|ье))\s*(\d+(?:\.\d+)?)\s*"
                     rf"(?:ч\.?\s*\d+\s*)?(?:п\.?\s*\d+\s*)?({codes})")
    found = []
    seen = set()
    for num, code in pat.findall(text):
        code_norm = re.sub(r"\s+", " ", code).strip()
        key = f"ст. {num} {code_norm}"
        if key not in seen:
            seen.add(key)
            found.append(key)
    return found


def detect_outcome(operative: str) -> str:
    op = operative.lower()
    if not op:
        return "не определено"
    has_sat = "удовлетвор" in op
    has_ref = "отказать" in op or "отказано" in op or "оставить без удовлетворения" in op
    has_part = "частично" in op
    if has_part and has_sat:
        return "удовлетворено частично"
    if has_sat and not has_ref:
        return "удовлетворено"
    if has_ref and not has_sat:
        return "отказано"
    if has_sat and has_ref:
        return "удовлетворено частично"
    return "не определено"


# --------------------------------------------------------------------------- #
#  Метаданные Пленума
# --------------------------------------------------------------------------- #
def parse_plenum_meta(filename: str, text: str) -> dict:
    fn = filename.replace("-", " ")
    num = ""
    m = re.search(r"№\s*(\d+)", fn) or re.search(r"№\s*(\d+)", text[:600])
    if m:
        num = m.group(1)
    date = ""
    m = re.search(rf"(\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}})", fn) \
        or re.search(rf"(\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}})", text[:600])
    if m:
        date = m.group(1)
    # Тема — строки после «№ N» и города/даты, начинаются с «О …»,
    # могут занимать несколько строк (продолжение со строчной буквы).
    lines = split_paragraphs(text)
    topic_parts: list[str] = []
    for ln in lines[:12]:
        if not topic_parts:
            if re.match(r"^[ОО]б?\s+[А-Яа-яё]", ln) and len(ln) < 250:
                topic_parts.append(ln)
        else:
            # продолжение заголовка: со строчной буквы или предлог-связка
            if re.match(r"^[а-яё]", ln) or ln.startswith(("и ", "Федерации")):
                topic_parts.append(ln)
            else:
                break
    topic = re.sub(r"\s+", " ", " ".join(topic_parts)).strip()
    return {"plenum_number": num, "plenum_date": date, "plenum_topic": topic}


# --------------------------------------------------------------------------- #
#  Сборка записей
# --------------------------------------------------------------------------- #
def build_decision(path: Path, idx: int, category: str) -> dict:
    text = read_document(path)
    paras = split_paragraphs(text)
    descriptive, motivational, operative, parsed = split_three_parts(paras)
    return {
        "doc_id": f"doc_{idx:04d}",
        "doc_type": "court_decision",
        "category": category,
        "source_file": path.name,
        "raw_text": text,
        "descriptive": descriptive,
        "motivational": motivational,
        "operative": operative,
        "outcome": detect_outcome(operative),
        "cited_laws": extract_cited_laws(text),
        "court": extract_court(text),
        "date": extract_date(text),
        "case_number": extract_case_number(text, path.name),
        "parsed": parsed,
    }


def build_plenum(path: Path, idx: int) -> dict:
    text = read_document(path)
    meta = parse_plenum_meta(path.name, text)
    return {
        "doc_id": f"plenum_{idx:04d}",
        "doc_type": "plenum",
        "category": "разъяснения ВС РФ",
        "source_file": path.name,
        "raw_text": text,
        "descriptive": "",
        "motivational": text,          # весь текст индексируется
        "operative": "",
        "outcome": "",
        "cited_laws": extract_cited_laws(text),
        "court": "Верховный Суд Российской Федерации",
        "date": meta["plenum_date"],
        "case_number": "",
        "parsed": True,
        **meta,
    }


# --------------------------------------------------------------------------- #
#  main
# --------------------------------------------------------------------------- #
def _content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def _write_jsonl_retry(path: Path, records: list[dict], attempts: int = 6) -> None:
    """Запись JSONL с ретраями: Windows иногда держит файл (антивирус/индексатор)."""
    import time as _t
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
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


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    records, n_parsed, n_failed, n_dup = [], 0, 0, 0
    seen_hashes: dict[str, str] = {}      # hash → doc_id (для дедупликации)
    idx = 0

    for folder, category in DECISION_SOURCES:
        files = sorted(folder.glob("*.docx"))
        print(f"[{category}] {folder.name}: {len(files)} файлов")
        for path in files:
            try:
                text = read_document(path)
            except Exception as e:  # noqa: BLE001
                print(f"  [ОШИБКА] {path.name[:60]}: {e}")
                n_failed += 1
                continue
            h = _content_hash(text)
            if h in seen_hashes:          # тот же документ уже есть в другой папке
                n_dup += 1
                continue
            idx += 1
            try:
                rec = build_decision(path, idx, category)
            except Exception as e:  # noqa: BLE001
                print(f"  [ОШИБКА] {path.name[:60]}: {e}")
                n_failed += 1
                idx -= 1
                continue
            seen_hashes[h] = rec["doc_id"]
            records.append(rec)
            n_parsed += int(rec["parsed"])

    plenums = sorted(PLENUMS_DIR.glob("*.docx"))
    print(f"[Пленумы] {len(plenums)} файлов")
    for i, path in enumerate(plenums, start=1):
        try:
            records.append(build_plenum(path, i))
        except Exception as e:  # noqa: BLE001
            print(f"  [ОШИБКА Пленум] {path.name[:60]}: {e}")
            n_failed += 1

    _write_jsonl_retry(OUT_PATH, records)

    n_dec = sum(1 for r in records if r["doc_type"] == "court_decision")
    from collections import Counter
    cats = Counter(r["category"] for r in records if r["doc_type"] == "court_decision")
    print("-" * 60)
    print(f"Записано в corpus.jsonl: {len(records)}")
    print(f"  из них решений: {n_dec}, пленумов: {len(records) - n_dec}")
    print(f"  по категориям: {dict(cats)}")
    print(f"  трёхчастно распарсено решений: {n_parsed}/{n_dec} "
          f"({n_parsed / max(n_dec, 1) * 100:.1f}%)")
    print(f"  дубликатов между папками пропущено: {n_dup}")
    print(f"  ошибок чтения: {n_failed}")
    print(f"Файл: {OUT_PATH}")


if __name__ == "__main__":
    main()
