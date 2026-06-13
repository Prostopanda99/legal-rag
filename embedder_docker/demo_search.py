# -*- coding: utf-8 -*-
"""
demo_search.py — демонстрация гибридного поиска (Adapted-C).

Запуск:
    python demo_search.py
    python demo_search.py "срок обращения в суд по спорам об увольнении"
    python demo_search.py --exp Adapted-A "восстановление на работе"
"""
import argparse
import io
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from src.retriever import Retriever

DEFAULT_QUERIES = [
    "восстановление на работе при сокращении штата и преимущественное право оставления",
    "пропуск срока обращения в суд по спору об увольнении, уважительные причины",
    "взыскание среднего заработка за время вынужденного прогула",
    "незаконное увольнение за прогул, нарушение порядка наложения взыскания",
    "компенсация морального вреда при незаконном увольнении",
]


def show(r: Retriever, query: str, top_k: int) -> None:
    print("\n" + "=" * 100)
    print("ЗАПРОС:", query)
    print("-" * 100)
    hits = r.search(query, top_k=top_k)
    if not hits:
        print("  (ничего не найдено)")
        return
    for i, h in enumerate(hits, 1):
        m = h.metadata
        tag = "ПЛЕНУМ" if h.doc_type == "plenum" else m.get("outcome", "")
        head = f"{i}. [{h.score:.4f}] {h.doc_id}  {m.get('court','')[:45]}  «{tag}»"
        print(head)
        snippet = " ".join(h.text.split())[:220]
        print("    ", snippet, "…")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*", help="текст запроса")
    ap.add_argument("--exp", default="Adapted-C", help="конфигурация эксперимента")
    ap.add_argument("--model", default=None,
                    help="переопределить модель эмбеддера (напр. bge-m3-api)")
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()

    print(f"Загрузка ретривера ({args.exp}, model={args.model or 'из конфига'}) …")
    r = Retriever.from_experiment(args.exp, model_override=args.model)

    queries = [" ".join(args.query)] if args.query else DEFAULT_QUERIES
    for q in queries:
        show(r, q, args.top_k)


if __name__ == "__main__":
    main()
