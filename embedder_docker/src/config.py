# -*- coding: utf-8 -*-
"""
config.py — единая конфигурация эксперимента (используется всеми модулями).
"""
from __future__ import annotations

import os
from pathlib import Path

# Корень проекта.
#   PROJECT_ROOT — задаётся в контейнере (=/app);
#   локально — родитель папки embedder_docker (config.py лежит в embedder_docker/src/).
ROOT = Path(os.environ.get("PROJECT_ROOT") or Path(__file__).resolve().parents[2])

# Каталог данных (сырьё + индексы + эмбеддинги). Тяжёлый — может жить на сетевом диске.
#   Переопределяется переменной LEGAL_RAG_DATA (напр. путь к сетевому диску),
#   иначе — <корень>/data.
DATA_DIR = Path(os.environ.get("LEGAL_RAG_DATA") or (ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "eval"
DENSE_DIR = DATA_DIR / "dense"          # dense-индексы: <коллекция>.npz (id + векторы)
BM25_DIR = PROCESSED / "bm25"
RESULTS_DIR = ROOT / "results"          # метрики/таблицы — рядом с проектом, не на диске данных

CORPUS_PATH = PROCESSED / "corpus.jsonl"
SUMMARIES_PATH = PROCESSED / "summaries.jsonl"  # LLM-резюме документов для SAC
QA_PATH = DATA_DIR / "candidates.jsonl"     # QA-датасет для оценки retrieval

# Папки сырья и их тематические категории (имена переопределяемы через env).
DECISION_SOURCES: list[tuple[Path, str]] = [
    (RAW_DIR / os.environ.get("DIR_RESTORATION", "sudact_decisions_restoration"),
     "восстановление на работе"),
    (RAW_DIR / os.environ.get("DIR_DISMISSAL", "sudact_nezakonnoe_uvolnenie_150"),
     "незаконное увольнение"),
]
PLENUMS_DIR = RAW_DIR / os.environ.get("DIR_PLENUMS", "plenums")

SEED = 42

# --- генерация / оценка через OpenRouter ---
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GEN_MODEL = "deepseek/deepseek-v3.2"        # генерация ответов
JUDGE_MODEL = "deepseek/deepseek-v4-flash"  # LLM-судья для RAGAS-метрик
RAG_TOP_K = 5                               # чанков в контекст генерации
EVAL_SAMPLE = 50                            # примеров для end-to-end оценки (дорого)
MAIN_EXP = "Adapted-C"                      # основной ретривер для генерации

# --- retrieval гиперпараметры ---
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
W_DENSE = 0.6
W_SPARSE = 0.4
PLENUM_BOOST = 1.3
TOP_K = 10

# --- конфигурации экспериментов ---
# chunking: flat|paragraph|structural|sac
# model:    USER-bge-m3|LaBSE-en-ru|mE5-large
# retrieval: dense|hybrid
EXPERIMENTS: dict[str, dict] = {
    "Baseline-1": {"chunking": "flat",       "model": "LaBSE-en-ru", "retrieval": "dense",  "lemmatize": False},
    "Baseline-2": {"chunking": "paragraph",  "model": "mE5-large",   "retrieval": "dense",  "lemmatize": False},
    "Adapted-A":  {"chunking": "structural", "model": "USER-bge-m3", "retrieval": "dense",  "lemmatize": False},
    "Adapted-B":  {"chunking": "structural", "model": "USER-bge-m3", "retrieval": "hybrid", "lemmatize": False},
    "Adapted-C":  {"chunking": "structural", "model": "USER-bge-m3", "retrieval": "hybrid", "lemmatize": True},
    "Adapted-D":  {"chunking": "sac",        "model": "USER-bge-m3", "retrieval": "hybrid", "lemmatize": True},
    # Изолированный ablation SAC на базовом bge-m3 (OpenRouter): обе стороны на одной
    # модели → разница = чистый эффект SAC (LLM-резюме vs structural без резюме).
    "SAC-noLLM":  {"chunking": "structural", "model": "bge-m3-api",  "retrieval": "hybrid", "lemmatize": True},
    "SAC-LLM":    {"chunking": "sac",        "model": "bge-m3-api",  "retrieval": "hybrid", "lemmatize": True},
}


def chunks_path(chunking: str) -> Path:
    return PROCESSED / f"chunks_{chunking}.jsonl"


def collection_name(chunking: str, model: str) -> str:
    """Имя dense-коллекции (chunking__model)."""
    safe_model = model.replace("/", "_").replace(".", "-")
    return f"{chunking}__{safe_model}"


def dense_path(chunking: str, model: str) -> Path:
    """Путь к dense-индексу (.npz: id + нормированные векторы)."""
    return DENSE_DIR / f"{collection_name(chunking, model)}.npz"


def bm25_name(chunking: str, lemmatize: bool) -> str:
    return f"{chunking}__{'lemma' if lemmatize else 'raw'}"
