# RAG-система для судебных актов РФ — образ для расчёта индексов на GPU.
# Базовый образ с PyTorch + CUDA 12.1 (GTX 1660 = Turing sm_75 поддерживается).
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# Системные пакеты (git нужен некоторым зависимостям HF)
RUN apt-get update && apt-get install -y --no-install-recommends \
        git tini && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Сначала зависимости (кэш слоёв)
COPY requirements-pipeline.txt .
RUN pip install --no-cache-dir -r requirements-pipeline.txt

# Код пайплайна
COPY src/ ./src/
COPY scripts/ ./scripts/

# Окружение: корень проекта, каталог данных, кэш моделей внутри тома
ENV PROJECT_ROOT=/app \
    LEGAL_RAG_DATA=/app/data \
    HF_HOME=/app/.hfcache \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    TOKENIZERS_PARALLELISM=false \
    EMBED_DEVICE=cuda \
    PYTHONUNBUFFERED=1

# tini — корректная обработка сигналов
ENTRYPOINT ["tini", "--", "python", "scripts/run_all.py"]
CMD ["--all"]
