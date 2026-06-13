# -*- coding: utf-8 -*-
"""
reference_metrics.py — реферативные метрики: сгенерированный ответ vs эталон.

  Exact Match — нормализованное точное совпадение (строго; для абстрактивных
                ответов ожидаемо ≈0, приводится для полноты).
  Token-F1    — пословное перекрытие (как в SQuAD): 2PR/(P+R).
  BERTScore   — семантическое сходство (мультиязычная BERT, lang=ru) — главная
                реферативная метрика для свободной генерации.

Вход:  data/eval/rag_answers.jsonl (answer vs ground_truth)
Выход: results/reference_metrics.csv

Запуск:
    python embedder_docker/src/reference_metrics.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from src import config as C

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default=str(C.EVAL_DIR / "rag_answers.jsonl"))
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.answers).open(encoding="utf-8")]
    recs = [r for r in recs if r.get("ground_truth")]
    preds = [r["answer"] for r in recs]
    golds = [r["ground_truth"] for r in recs]
    types = [r.get("question_type", "—") for r in recs]
    print(f"Реферативные метрики: {len(recs)} пар (ответ vs эталон)\n")

    em = [exact_match(p, g) for p, g in zip(preds, golds)]
    f1 = [token_f1(p, g) for p, g in zip(preds, golds)]

    print("BERTScore (мультиязычная BERT, lang=ru) — загрузка модели/расчёт …")
    from bert_score import score as bert_score
    P, R, F = bert_score(preds, golds, lang="ru", verbose=False,
                         rescale_with_baseline=False)
    bsf = F.tolist()

    def avg(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n" + "=" * 56)
    print(f"{'Метрика':<22}{'Среднее':>10}")
    print("-" * 56)
    print(f"{'Exact Match':<22}{avg(em):>10.3f}")
    print(f"{'Token-F1':<22}{avg(f1):>10.3f}")
    print(f"{'BERTScore-F1':<22}{avg(bsf):>10.3f}")
    print(f"{'BERTScore-P':<22}{avg(P.tolist()):>10.3f}")
    print(f"{'BERTScore-R':<22}{avg(R.tolist()):>10.3f}")
    print("=" * 56)

    by = defaultdict(lambda: {"em": [], "f1": [], "bs": []})
    for t, e, ff, b in zip(types, em, f1, bsf):
        by[t]["em"].append(e); by[t]["f1"].append(ff); by[t]["bs"].append(b)
    print("\nПо типам вопросов:")
    print(f"{'тип':<22}{'EM':>8}{'F1':>8}{'BERTScore':>12}")
    for t in sorted(by):
        b = by[t]
        print(f"{t:<22}{avg(b['em']):>8.3f}{avg(b['f1']):>8.3f}{avg(b['bs']):>12.3f}")

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / "reference_metrics.csv"
    with out.open("w", encoding="utf-8") as f:
        f.write("metric,mean,n\n")
        f.write(f"exact_match,{avg(em):.4f},{len(em)}\n")
        f.write(f"token_f1,{avg(f1):.4f},{len(f1)}\n")
        f.write(f"bertscore_f1,{avg(bsf):.4f},{len(bsf)}\n")
        f.write(f"bertscore_p,{avg(P.tolist()):.4f},{len(preds)}\n")
        f.write(f"bertscore_r,{avg(R.tolist()):.4f},{len(preds)}\n")
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()
