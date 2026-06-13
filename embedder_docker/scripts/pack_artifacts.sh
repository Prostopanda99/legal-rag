#!/usr/bin/env bash
# Упаковать результаты расчёта для переноса на локальную машину.
# Запускать из КОРНЯ проекта (родителя embedder_docker):
#   bash embedder_docker/scripts/pack_artifacts.sh
set -euo pipefail

OUT="artifacts_$(date +%Y%m%d_%H%M).tar.gz"

tar czf "$OUT" \
    data/dense \
    data/processed/corpus.jsonl \
    data/processed/chunks_*.jsonl \
    data/processed/bm25 \
    results 2>/dev/null || true

echo "Готово: $OUT  ($(du -h "$OUT" | cut -f1))"
echo "Скопируйте на локальную машину, например:"
echo "  scp <user>@<server>:$(pwd)/$OUT ."
echo "Затем распакуйте в КОРНЕ локального проекта:  tar xzf $OUT"
