# Скрипты дополнительной оценки

Post-hoc анализ результатов экспериментов. Скрипты работают с уже готовыми
индексами и результатами retrieval — повторное индексирование не требуется.

| Скрипт | Назначение | Результат |
|---|---|---|
| `bootstrap_significance.py` | 95% доверительные интервалы метрик retrieval (Recall@k, MRR) и проверка статистической значимости попарных приростов методом paired bootstrap | `bootstrap_results.json` |
| `ragas_baseline2.py` | RAGAS-оценка конфигурации Baseline-2 как второй точки для анализа связи IR-метрик и качества генерации (гипотеза Г5) | `ragas_baseline2.json` |

## bootstrap_significance.py

Оценивает устойчивость метрик и отвечает на вопрос «является ли наблюдаемый
прирост статистически значимым». Bootstrap CI — стандартный приём в IR/NLP.

Вход: `per_query_results.json` — `{config_name: [ранг_золотого_документа, ...]}`
по 270 вопросам (формирование описано в комментарии в начале скрипта).

```bash
pip install numpy
python bootstrap_significance.py
```

Параметры: 10 000 итераций, доверительный уровень 0.95, `seed = 42`.

## ragas_baseline2.py

Считает RAGAS (Faithfulness, Answer Relevancy, Context Precision, Context Recall)
для Baseline-2 и сравнивает с Adapted-C — это даёт вторую точку для проверки
связи качества поиска и качества ответа.

Вход: `ragas_questions_50.json` — те же 50 вопросов, что и для RAGAS Adapted-C.
Требуется ключ OpenRouter и подключение ретривера Baseline-2 (см.
`get_baseline2_retriever`).

```bash
pip install ragas datasets langchain-openai
export OPENROUTER_API_KEY=sk-or-...
python ragas_baseline2.py
```
