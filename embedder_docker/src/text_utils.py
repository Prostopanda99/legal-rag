# -*- coding: utf-8 -*-
"""
text_utils.py — токенизация и (опц.) морфологическая нормализация для BM25.

Ablation лемматизации — одна из задач работы (Adapted-B без лемм, Adapted-C с
леммами через pymorphy3). Лемматизатор кэширует разбор слов для скорости.
"""
from __future__ import annotations

import functools
import re

import pymorphy3

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)

# Короткий список русских стоп-слов (служебные части речи, частые предлоги/союзы).
STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
    "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
    "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "они",
    "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем", "была",
    "сам", "чтоб", "без", "будто", "чего", "раз", "тоже", "себе", "под", "будет",
    "ж", "тогда", "кто", "этот", "того", "потому", "этого", "какой", "совсем",
    "ним", "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее",
    "были", "куда", "зачем", "всех", "никогда", "можно", "при", "об", "хотя",
    "это", "эта", "эти", "которые", "которых", "также", "более", "г", "ст",
}

_morph = pymorphy3.MorphAnalyzer()


def tokenize(text: str) -> list[str]:
    """Базовая токенизация: нижний регистр, только буквы/цифры, без стоп-слов."""
    toks = _TOKEN_RE.findall(text.lower())
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


@functools.lru_cache(maxsize=300_000)
def _lemma(word: str) -> str:
    return _morph.parse(word)[0].normal_form


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    return [_lemma(t) for t in tokens]


def preprocess(text: str, lemmatize: bool = False) -> list[str]:
    """Полный конвейер: токены (+ леммы) для BM25."""
    toks = tokenize(text)
    if lemmatize:
        toks = lemmatize_tokens(toks)
    return toks


if __name__ == "__main__":
    s = "Суд восстановил работника на работе и взыскал заработную плату за вынужденный прогул."
    print("tokens:", tokenize(s))
    print("lemmas:", preprocess(s, lemmatize=True))
