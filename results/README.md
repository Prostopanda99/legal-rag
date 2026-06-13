# results

Метрики, сводки и итоговые отчёты экспериментов. Все числа воспроизводимы кодом
пайплайна из [`../embedder_docker/`](../embedder_docker/): индексы и ответы
строятся на сервере/локально, затем считаются метрики (см. таблицу скриптов ниже).

## Состав каталога

| Файл | Что это | Чем создан |
|---|---|---|
| `retrieval_metrics.csv` | Recall@1/5/10 и MRR по 6 конфигурациям (270 вопросов) | `evaluator.py` |
| `retrieval_summary.md` | Разбор результатов retrieval (таблицы, выводы) | авторская сводка по CSV |
| `ragas_metrics.csv` | RAGAS-метрики основной конфигурации Adapted-C (50 вопросов) | `evaluator_ragas.py` |
| `ragas_metrics_Baseline-2.csv` | Те же метрики для Baseline-2 (вторая точка) | `evaluator_ragas.py --out` |
| `ragas_summary.md` | Разбор end-to-end оценки (RAGAS) | авторская сводка по CSV |
| `reference_metrics.csv` | Реферативные метрики: EM, Token-F1, BERTScore | `reference_metrics.py` |
| `reference_summary.md` | Разбор реферативных метрик | авторская сводка по CSV |
| `experiment_report.md` | Сводный отчёт по всем экспериментам (материал главы «Результаты») | авторский текст |
| `rag_answers_eval.jsonl` | Ответы системы + контексты для end-to-end оценки (50 вопросов) | `generator.py` |
| `rag_answers_all_configs.jsonl` | Ответы всех 6 конфигураций (для сравнения) | `generator.py` |
| `Отчёт_эксперименты_RAG.docx` | Сводный отчёт в формате Word | собран из `experiment_report.md` |
| `Приложение_А_QA-датасет.docx` | Приложение А: QA-датасет в формате Word | приложение к работе |

> Тяжёлые исходные артефакты (корпус, чанки, индексы, эмбеддинги) лежат в `data/`
> и в репозиторий не входят — воспроизводятся пайплайном.

---

## Скрипты, использованные для получения результатов

Полная цепочка — от сырья до метрик. Пути указаны относительно корня репозитория.

### 1. Подготовка корпуса и индексов

| Скрипт | Что делает | Результат |
|---|---|---|
| `embedder_docker/src/parser.py` | Парсинг `.docx`/RTF судебных актов в трёхчастную структуру | `data/processed/corpus.jsonl` |
| `embedder_docker/src/sac_chunking.py` | LLM-резюме документов для стратегии SAC | `data/processed/summaries.jsonl` |
| `embedder_docker/src/chunker.py` | Нарезка на фрагменты (4 стратегии: flat / paragraph / structural / sac) | `data/processed/chunks_*.jsonl` |
| `embedder_docker/src/embedder.py` | Плотные эмбеддинги (sentence-transformers / API) | — (используется индексатором) |
| `embedder_docker/src/indexer.py` | Построение BM25 (`.pkl`) и dense-индексов (`.npz`) | `data/processed/bm25/`, `data/dense/` |
| `embedder_docker/scripts/run_all.py` | Оркестратор: парсинг → чанкинг → BM25 → dense (на GPU) | все индексы матрицы |

Вспомогательные модули: `text_utils.py` (токенизация, лемматизация pymorphy3),
`dense_store.py` (хранение/точный косинусный поиск по `.npz`), `config.py`
(единая конфигурация: модели, гиперпараметры RRF, матрица экспериментов).

### 2. Поиск (retrieval) и его оценка

| Скрипт | Что делает | Результат |
|---|---|---|
| `embedder_docker/src/retriever.py` | Гибридный поиск: dense + BM25 + RRF (+ буст Пленума) | — (используется оценщиком) |
| `embedder_docker/src/evaluator.py` | Оценка retrieval по 270 вопросам (Recall@k, MRR) | `retrieval_metrics.csv` |

### 3. Генерация ответов и сквозная оценка

| Скрипт | Что делает | Результат |
|---|---|---|
| `embedder_docker/src/generator.py` | Генерация ответов RAG (DeepSeek V3.2) по извлечённым фрагментам | `data/eval/rag_answers_*.jsonl` |
| `embedder_docker/src/evaluator_ragas.py` | RAGAS-метрики (Faithfulness, Answer Relevancy, Context Precision/Recall); судья — DeepSeek V4 Flash | `ragas_metrics.csv` |
| `embedder_docker/src/reference_metrics.py` | Реферативные метрики: Exact Match, Token-F1, BERTScore | `reference_metrics.csv` |

### 4. Дополнительный статистический анализ

| Скрипт | Что делает | Результат |
|---|---|---|
| `embedder_docker/scripts/evaluation/bootstrap_significance.py` | Доверительные интервалы (bootstrap) и значимость попарных приростов | — |
| `embedder_docker/scripts/evaluation/ragas_baseline2.py` | RAGAS для Baseline-2 как второй точки анализа | — |

---

## Демонстрация поиска

Локально, на готовых индексах:

```bash
python embedder_docker/demo_search.py --exp Adapted-C
python embedder_docker/demo_search.py "срок обращения в суд по спорам об увольнении"
```

Расчёт индексов на GPU-сервере описан в
[`../embedder_docker/README_SERVER.md`](../embedder_docker/README_SERVER.md).
