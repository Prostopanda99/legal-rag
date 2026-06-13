# Результаты end-to-end оценки (RAGAS-стиль)

Выборка: **50 вопросов** из `data/candidates.jsonl` (seed=42). Ретривер —
**Adapted-C** (structural + USER-bge-m3 + hybrid RRF + леммы), топ-5 фрагментов в
контекст. Генерация — **DeepSeek V3.2**. Судья метрик — **DeepSeek V4 Flash**.
Метрики реализованы по методологии RAGAS (Es et al., 2024) без библиотеки ragas
(она тянет sklearn, заблокированный политикой Windows).

## Сводная таблица

| Метрика | Среднее | n |
|---|---|---|
| Faithfulness | 0.834 | 47 |
| Answer Relevancy | 0.820 | 50 |
| Context Precision | 0.655 | 50 |
| Context Recall | 0.504 | 48 |

## По типам вопросов

| Тип | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---|---|---|
| motivation | 0.824 | 0.862 | 0.544 | 0.488 |
| outcome_prediction | 0.845 | 0.833 | 0.881 | 0.528 |
| thematic | 0.850 | 0.733 | 0.779 | 0.524 |

## Вторая точка: Adapted-C vs Baseline-2 (связь IR-метрик и качества)

Чтобы проверить, переносится ли преимущество лучшего ретривера на end-to-end качество,
RAGAS посчитан и для **Baseline-2** на тех же 50 вопросах
(`results/ragas_metrics_Baseline-2.csv`):

| Метрика | Baseline-2 | Adapted-C (★) |
|---|---|---|
| Faithfulness | **0.863** | 0.835 |
| Answer Relevancy | 0.700 | **0.820** |
| Context Precision | 0.570 | **0.655** |
| Context Recall | 0.365 | **0.504** |

**Вывод:** у Adapted-C (лучшие IR-метрики) выше Answer Relevancy, Context Precision и
Context Recall — связь «лучше retrieval → лучше ответ» подтверждается по трём метрикам
из четырёх. Faithfulness у Adapted-C чуть **ниже**: эта метрика измеряет опору ответа на
*извлечённый* контекст, а не его качество — при более слабом контексте модель отвечает
осторожнее, отсюда формально выше «верность». Поэтому Faithfulness не следует читать как
меру качества системы в отрыве от Context Recall/Precision.

## Выводы

1. **Генерация качественная и грунтованная.** Faithfulness 0.83 — ответы почти не
   выходят за пределы контекста (низкие галлюцинации, заслуга строгого промпта).
   Answer Relevancy 0.82 — ответы по существу отвечают на вопрос.
2. **Узкое место — retrieval, не генерация.** Context Precision 0.66 и Context
   Recall 0.50 ниже метрик ответа; они отражают качество поиска (у Adapted-C
   Recall@5 ≈ 0.46) и одно-золотую разметку QA. Вывод для работы: дальнейший рост
   end-to-end качества лежит в улучшении retrieval (реранкинг, расширение запроса).
3. **По типам:** генерация ровно хороша везде; Context Precision максимальна для
   `outcome_prediction` (0.88) — такие вопросы лучше «ловят» релевантные дела;
   `thematic` имеет чуть меньший Answer Relevancy (0.73) — вопросы более общие.

## Оговорки

- LLM-судья (DeepSeek V4 Flash) — оценка приблизительная; часть ответов судьи не
  распарсилась как JSON и исключена (n=47–48 из 50).
- Одно золото на вопрос → Context Recall — нижняя оценка (эталон писался по одному
  исходному делу, а в контекст попадают и другие релевантные дела).
- Источник: `results/ragas_metrics.csv`, ответы — `data/eval/rag_answers.jsonl`.
