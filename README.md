# Гибридный RAG для поиска судебной практики РФ (трудовые споры)

Исследование методов повышения качества поиска релевантной судебной практики в
RAG-системе на корпусе судебных актов РФ о трудовых спорах: структурные стратегии
разбиения текста (chunking), гибридный retrieval (dense + BM25 + RRF), морфологическая
нормализация и SAC (резюме документа в каждом чанке).

Репозиторий магистерской диссертации: «Методы повышения качества поиска релевантной
судебной практики с использованием гибридного retrieval и стратегий разбиения текста».

## Ключевые результаты

Оценка на 270 вопросах (метрики на уровне документов):

| Конфигурация | chunking | retrieval | Recall@10 | MRR |
|---|---|---|---|---|
| Baseline-1 (LaBSE) | flat | dense | 0.248 | 0.122 |
| Baseline-2 (mE5) | paragraph | dense | 0.496 | 0.274 |
| Adapted-A (bge-m3) | structural | dense | 0.463 | 0.288 |
| Adapted-B | structural | hybrid | 0.585 | 0.356 |
| Adapted-C * | structural | hybrid + леммы | 0.574 | 0.360 |
| **SAC-LLM** | **SAC (LLM-резюме)** | **hybrid + леммы** | **0.652** | **0.461** |

* — основной предлагаемый метод (Adapted-C).

- **Гибрид >> dense** (+26% Recall@10 к плотному поиску).
- **Настоящий SAC с LLM-резюме — лучший метод** (MRR 0.461; +31% к structural).
- End-to-end (RAGAS): Faithfulness 0.83, Answer Relevancy 0.82.

Полные таблицы, сводный отчёт и описание скриптов — в [`results/`](results/).

## Структура репозитория

```
.
├── embedder_docker/     # пайплайн: код + Docker для расчёта индексов на GPU
│   ├── src/             # parser, chunker, sac_chunking, embedder, indexer,
│   │                    #   retriever, generator, evaluator, evaluator_ragas,
│   │                    #   reference_metrics, dense_store, text_utils, config
│   ├── scripts/         # run_all.py (оркестратор), pack_artifacts.sh,
│   │                    #   evaluation/ (bootstrap-значимость, доп. RAGAS)
│   ├── Dockerfile, docker-compose.yml, requirements-pipeline.txt
│   ├── demo_search.py   # демо гибридного поиска
│   └── README_SERVER.md # запуск расчёта на GPU-сервере
├── data_maning/         # скрипты сбора корпуса с sudact.ru
├── dataset_release/     # открытый QA-датасет: 270 вопросов + датащит
├── results/             # метрики (CSV), сводки, отчёт, приложения (.md/.docx)
└── requirements.txt     # зависимости локального окружения
```

Поиск выполняется точным косинусным сравнением плотных эмбеддингов (numpy, формат
`.npz`) в сочетании с BM25; индексы строятся пайплайном `embedder_docker/`.

## Данные

Тяжёлые данные проекта — исходный корпус судебных актов, чанки, BM25- и dense-индексы,
эмбеддинги  — в репозиторий не входят и размещены на яндекс диске:

https://disk.yandex.ru/d/AA34wYoNlQrjsQ

Чтобы воспользоваться готовыми индексами, скачайте каталог `data/` и поместите его в
корень репозитория, либо укажите путь к нему через переменную окружения
`LEGAL_RAG_DATA`:

```powershell
$env:LEGAL_RAG_DATA = "D:\legal_rag_data"   # Windows
```
```bash
export LEGAL_RAG_DATA=/mnt/share/legal_rag_data   # Linux
```

Данные также полностью воспроизводимы: сбор корпуса — `data_maning/`, обработка и
построение индексов — `embedder_docker/`. Описание состава `data/` — в файле
`data/README.md` (внутри каталога данных).

## Открытый QA-датасет

Первый открытый русскоязычный QA-датасет по судебным актам о трудовых спорах —
[`dataset_release/`](dataset_release/): **270 вопросов** (motivation / thematic /
outcome_prediction), эталонные ответы, документ-источник.

```python
import json
data = [json.loads(l) for l in open("dataset_release/legal_qa_ru_labor.jsonl", encoding="utf-8")]
```

## Установка и запуск

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Для генерации ответов и оценки нужен ключ доступа к OpenRouter — создайте в корне
файл `.env` со строкой:

```
OPENROUTER_API_KEY=sk-or-...
```

Стек: `deepvk/USER-bge-m3` (эмбеддинги) · точный косинус (numpy, `.npz`) · BM25Okapi +
pymorphy3 · RRF (k=60, веса 0.6/0.4) + буст Пленума · DeepSeek V3.2 (генерация) ·
DeepSeek V4 Flash (оценка RAGAS).

**Расчёт индексов на GPU-сервере** (Docker) — см. [`embedder_docker/README_SERVER.md`](embedder_docker/README_SERVER.md):
```bash
cd embedder_docker && docker compose run --rm pipeline --all
```

**Демо поиска** (локально, индексы из `data/` уже на месте):
```bash
python embedder_docker/demo_search.py "срок обращения в суд по спорам об увольнении"
```
