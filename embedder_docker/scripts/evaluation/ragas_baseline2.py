"""
RAGAS-оценка конфигурации Baseline-2 — вторая точка для проверки связи
IR-метрик и качества генерации (гипотеза Г5).

Назначение:
  В основном эксперименте RAGAS посчитан для Adapted-C. Чтобы проверить
  гипотезу «лучшие IR-метрики → выше Faithfulness / Context Recall», нужна
  вторая точка — конфигурация с более низкими IR-метриками. Baseline-2
  (Recall@5 = 0.367 против 0.463 у Adapted-C) служит такой точкой.

Что делает:
  - берёт те же 50 вопросов, что использовались для RAGAS Adapted-C;
  - прогоняет их через retrieval Baseline-2 (flat chunking + mE5) и генерацию;
  - считает RAGAS: Faithfulness, Answer Relevancy, Context Precision, Context Recall;
  - сравнивает с Adapted-C.

Требования:
  pip install ragas datasets langchain-openai
  Индекс Baseline-2 должен быть построен заранее.

Входные данные:
  ragas_questions_50.json — те же 50 вопросов:
    [{"question": "...", "ground_truth": "эталонный ответ"}, ...]

Запуск:
  export OPENROUTER_API_KEY=sk-or-...
  python ragas_baseline2.py
"""

import os
import json
from pathlib import Path

# ── Конфигурация ─────────────────────────────────────────────────────────────
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
JUDGE_MODEL = "deepseek/deepseek-chat"        # судья (тот же, что для Adapted-C)
GEN_MODEL = "deepseek/deepseek-chat"          # генератор
N_QUESTIONS = 50

# Результаты Adapted-C для сравнения (из основного эксперимента)
ADAPTED_C_RAGAS = {
    "faithfulness": 0.835,
    "answer_relevancy": 0.820,
    "context_precision": 0.655,
    "context_recall": 0.504,
}


def load_questions(path="ragas_questions_50.json"):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Не найден {path}. Это те же 50 вопросов, на которых считался RAGAS для Adapted-C. "
            'Формат: [{"question": "...", "ground_truth": "..."}, ...]'
        )
    return json.load(open(p, encoding="utf-8"))


# ── Подключение retriever Baseline-2 ─────────────────────────────────────────
def get_baseline2_retriever():
    """
    Возвращает объект-ретривер Baseline-2 (flat chunking + multilingual-e5-large),
    построенный кодом проекта (см. retriever.py). Пример:
        from retriever import build_retriever
        return build_retriever(config="baseline_2")
    """
    raise NotImplementedError(
        "Подключите ретривер Baseline-2 (flat chunking + mE5), создаваемый "
        "кодом проекта (см. retriever.py / evaluate_retrieval.py)."
    )


def generate_answer(question, context_chunks, client):
    """Генерация ответа на основе извлечённого контекста."""
    context = "\n\n".join(context_chunks)
    prompt = (
        "Ты — помощник по поиску судебной практики. Ответь на вопрос пользователя, "
        "опираясь ИСКЛЮЧИТЕЛЬНО на приведённые фрагменты судебных решений. "
        "Если информации недостаточно — так и скажи.\n\n"
        f"ФРАГМЕНТЫ:\n{context}\n\n"
        f"ВОПРОС: {question}\n\nОТВЕТ:"
    )
    resp = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
    )
    return resp.choices[0].message.content.strip()


def main():
    if not OPENROUTER_KEY:
        raise RuntimeError("Установите OPENROUTER_API_KEY в переменных окружения.")

    from openai import OpenAI
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness, answer_relevancy, context_precision, context_recall
    )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    questions = load_questions()[:N_QUESTIONS]
    print(f"Загружено вопросов: {len(questions)}")

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_KEY)
    retriever = get_baseline2_retriever()

    # ── Сбор данных для RAGAS ──
    print("Прогон Baseline-2 (retrieval + генерация)...")
    eval_rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for i, qa in enumerate(questions, 1):
        q = qa["question"]
        contexts = retriever.retrieve(q, top_k=5)        # список текстов чанков
        answer = generate_answer(q, contexts, client)
        eval_rows["question"].append(q)
        eval_rows["answer"].append(answer)
        eval_rows["contexts"].append(contexts)
        eval_rows["ground_truth"].append(qa["ground_truth"])
        print(f"  [{i}/{len(questions)}] обработан")

    dataset = Dataset.from_dict(eval_rows)

    # ── Судья RAGAS ──
    judge_llm = ChatOpenAI(
        model=JUDGE_MODEL,
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_KEY,
        temperature=0.0,
    )

    print("\nЗапуск RAGAS-оценки...")
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
    )

    # ── Сравнение с Adapted-C ──
    print("\n" + "=" * 64)
    print("СРАВНЕНИЕ RAGAS: Baseline-2 vs Adapted-C (50 вопросов)")
    print("=" * 64)
    print(f"{'Метрика':<22}{'Baseline-2':>12}{'Adapted-C':>12}{'Δ':>10}")
    print("-" * 64)
    b2 = {}
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        val = float(result[metric])
        b2[metric] = round(val, 3)
        ac = ADAPTED_C_RAGAS[metric]
        delta = ac - val
        print(f"{metric:<22}{val:>12.3f}{ac:>12.3f}{delta:>+10.3f}")

    # ── Вывод по Г5 ──
    print("\n" + "=" * 64)
    faith_ok = ADAPTED_C_RAGAS["faithfulness"] > b2["faithfulness"]
    ctx_ok = ADAPTED_C_RAGAS["context_recall"] > b2["context_recall"]
    if faith_ok and ctx_ok:
        print("✓ Г5 ПОДТВЕРЖДАЕТСЯ: у Adapted-C (лучшие IR-метрики) Faithfulness")
        print("  и Context Recall выше, чем у Baseline-2.")
    elif faith_ok or ctx_ok:
        print("◐ Г5 ЧАСТИЧНО: преимущество Adapted-C прослеживается не по всем метрикам.")
    else:
        print("✗ Г5 НЕ подтверждается на этих данных — требуется пересмотр формулировки.")

    Path("ragas_baseline2.json").write_text(
        json.dumps({"baseline_2": b2, "adapted_c": ADAPTED_C_RAGAS},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n✓ Результаты сохранены → ragas_baseline2.json")


if __name__ == "__main__":
    main()
