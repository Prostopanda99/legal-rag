# Расчёт индексов на GPU-сервере (Docker)

Собрать индексы RAG-системы на сервере с GPU (Xeon + GTX 1660), затем перенести
результаты на локальную машину для поиска и оценки.

С GPU эмбеддинг ускоряется в десятки раз: вся матрица считается за минуты,
на **точной** модели `deepvk/USER-bge-m3` и настоящих базовых моделях
(LaBSE, mE5) — без OpenRouter и без компромиссов по методологии.

Структура проекта (важно для путей):
```
<корень>/
├── embedder_docker/   ← здесь Dockerfile, compose, src/, scripts/ (отсюда запускаем)
├── data/              ← raw + processed + dense (монтируется в контейнер)
│   └── raw/{sudact_decisions_restoration, sudact_nezakonnoe_uvolnenie_150, plenums}
└── results/
```

---

## 0. Что нужно на сервере (один раз)

- **Docker** (`docker --version`)
- **NVIDIA-драйвер** (`nvidia-smi`)
- **NVIDIA Container Toolkit** — чтобы контейнер видел GPU:
  ```bash
  sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi   # проверка
  ```

---

## 1. Перенести проект на сервер

Перенесите весь проект, сохранив структуру (минимум: `embedder_docker/` и `data/raw/`).
Тяжёлый `.venv` и кэш моделей переносить НЕ нужно.

```bash
# архивом (с локальной машины):
tar czf project.tgz embedder_docker data/raw results
scp project.tgz <user>@<server>:~/
# на сервере:
mkdir legal_rag && tar xzf project.tgz -C legal_rag && cd legal_rag
```
> Если данные на сервере лежат не в `./data`, а на сетевом диске — см. переменную
> `HOST_DATA` в шаге 3.

---

## 2. Собрать образ

```bash
cd ~/legal_rag/embedder_docker
docker compose build          # ~5–10 мин (тянет базовый образ PyTorch+CUDA)
```

---

## 3. Запустить расчёт

```bash
cd ~/legal_rag/embedder_docker

# вся матрица (deepvk + LaBSE + mE5) — для диссертации:
docker compose run --rm pipeline --all
# или только основной метод (deepvk bge-m3: structural + sac):
docker compose run --rm pipeline --main
```

Этапы: парсинг → чанкинг → BM25 → dense-эмбеддинги на GPU. Первый запуск скачает
модели (~5.4 ГБ для `--all`) в `embedder_docker/hfcache` (потом из кэша).

**Время на GTX 1660** (после загрузки моделей): `--main` ≈ 10–15 мин, `--all` ≈ 25–45 мин.
Идемпотентно: готовые индексы пропускаются (полный пересчёт — `--force`).
Не хватает 6 ГБ VRAM → уменьшите `EMBED_BATCH` (32/16) в `docker-compose.yml`.

**Данные не в `../data`?** Укажите путь хоста:
```bash
HOST_DATA=/mnt/share/legal_rag_data docker compose run --rm pipeline --all
```

Фоном (переживёт закрытие терминала):
```bash
docker compose run -d --name magrun pipeline --all
docker logs -f magrun        # смотреть; Ctrl+C не останавливает расчёт
```

---

## 4. Что получится (артефакты в `../data` и `../results`)

```
data/dense/*.npz                   # dense-эмбеддинги (id + нормированные векторы)
data/processed/corpus.jsonl        # распарсенный корпус (640 док.)
data/processed/chunks_*.jsonl      # чанки 4 стратегий
data/processed/bm25/*.pkl          # BM25-индексы
```
Имена dense-файлов: `structural__USER-bge-m3.npz`, `sac__USER-bge-m3.npz`,
`flat__LaBSE-en-ru.npz`, `paragraph__mE5-large.npz`.

---

## 5. Забрать результаты на локальную машину

На сервере (из КОРНЯ проекта, не из embedder_docker):
```bash
cd ~/legal_rag
bash embedder_docker/scripts/pack_artifacts.sh     # → artifacts_<дата>.tar.gz
```
На локальной машине (в КОРНЕ проекта):
```bash
scp <user>@<server>:~/legal_rag/artifacts_*.tar.gz .
tar xzf artifacts_*.tar.gz             # распакует data/dense и data/processed
```

---

## 6. Использовать локально

Поиск использует готовые индексы; модель нужна только для кодирования **запроса**
(пара секунд на CPU):
```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe embedder_docker\demo_search.py --exp Adapted-C
.\.venv\Scripts\python.exe embedder_docker\demo_search.py "срок обращения в суд по спорам об увольнении"
```


---
