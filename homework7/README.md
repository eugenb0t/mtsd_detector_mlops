# ДЗ 7 — GraphRAG на MultiHopRAG

Реализация учебного retrieval-эксперимента по заданию [GraphRAG](https://docs.google.com/document/d/1lzjk4eobDOzlGId5JFCbT2Scc3go9it1C1hIYLLtG1E/edit?usp=sharing): граф по корпусу из 609 статей, оценка четырёх типов вопросов и сравнение качества с бюджетом токенов. Исходные данные — [MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG). Использованы все 2,556 запросов: 816 inference, 856 comparison, 583 temporal, 301 null. Поскольку результаты всего набора просматривались в ходе разработки, оценки exploratory; post-hoc разрез не является независимым holdout.

## Воспроизведение

Команды выполняются из `homework7/`:

```bash
../.venv/bin/python src/build_graph.py
../.venv/bin/python src/prune_graph.py
../.venv/bin/python src/benchmark.py
../.venv/bin/python src/plot_context_compression.py
../.venv/bin/python src/split_audit.py
../.venv/bin/python src/demo.py --type comparison_query
../.venv/bin/python src/demo.py --type temporal_query
../.venv/bin/python src/demo.py --type null_query
../.venv/bin/python src/visualize_graph.py
../.venv/bin/python src/verify.py
```

Сначала в корне проекта создайте окружение: `uv sync --project .. --python 3.13`. Homework-only зависимости установите в `.venv` из корня:

```bash
uv pip install --python .venv/bin/python spacy==3.8.11 tiktoken==0.12.0 matplotlib==3.11.2
uv pip install --python .venv/bin/python https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

Эти homework-only зависимости не добавлены в runtime `pyproject.toml`.

`demo.py` выполняет retrieval заново по compact-индексу, а не читает сохранённые результаты. Для двух подготовленных multi-hop вопросов он также строит короткий extractive вывод по предложениям из найденных статей: извлечение и заключение rule-based, без LLM и без чтения эталонного ответа. Этот пример показывает цепочку доказательств, а не измеряет качество генерации ответа. Можно передать произвольный запрос, например `../.venv/bin/python src/demo.py --query "Which articles report changes at Flexport?"`. Примеры в `results/live_*.log` сохраняют запуск comparison, temporal и null.

## Граф и pruning

`results/graph.json` — полный provenance-граф: 56,730 entity nodes, 41,896 fact nodes, 30,332 spaCy subject–verb–object (SVO) рёбер, 113,369 mention-рёбер, 60,986 surface-predicate рёбер и 814,685 производных co-occurrence рёбер. Он генерируется `src/build_graph.py`; из-за размера 121 MiB это локальный воспроизводимый промежуточный файл, исключённый из Git. В репозитории сохраняется компактный query-time граф и graph-example visual. Узлы предложений полного графа содержат исходный текст, `source_id`, `sentence_id`, URL, дату публикации и даты из текста. SVO — автоматическое shallow extraction; границы сущностей и аргументов не проверялись вручную.

![Пример извлечённого подграфа и provenance](figures/graph_example.png)

`src/prune_graph.py` строит query-time индекс `results/graph_compact.json`: нормализует дублирующиеся entity labels, удаляет entity hubs (>30 документов) и общие функциональные labels, удаляет surface predicates и materialized co-occurrence edges, схлопывает одинаковые SVO relations и предложения внутри одной статьи, сохраняя ссылки на все supporting facts. Производные article–entity связи вычисляются из mention index. Это снижает индекс с 39,342,860 до 3,250,306 токенов `cl100k_base` (91.7%); размер JSON уменьшается с 127,139,324 до 10,314,980 байт. Полная детализация — в `results/graph_index_stats.json`. Токенизатор `cl100k_base` — общий измерительный proxy; отдельная модель генерации не задана.

## Retrieval-эксперимент

BM25 использует k1=1.5, b=0.75; hybrid — reciprocal-rank fusion BM25 и sparse TF-IDF cosine. GraphRAG relation rerank и 1-hop expansion используют эти же кандидаты; pruned GraphRAG работает по компактному entity/SVO индексу. Приведены evidence Recall@k, MRR@5, Hit@5 и среднее число токенов в title+body top-k. Контекстный счёт не включает текст вопроса и system prompt.

| Система | Recall@5 | MRR@5 | Hit@5 | cl100k tokens/query, k=5 |
|---|---:|---:|---:|---:|
| BM25 | 0.7112 | 0.8120 | 0.9694 | 12,267 |
| Hybrid BM25+TF-IDF | 0.7174 | 0.8251 | 0.9783 | 11,479 |
| GraphRAG relation rerank | 0.7107 | 0.8181 | 0.9752 | 11,835 |
| GraphRAG 1-hop | 0.6395 | 0.6749 | 0.9282 | 15,524 |
| GraphRAG pruned | 0.7133 | 0.8191 | 0.9765 | 11,723 |

![Recall и расход токенов с Pareto frontier](figures/retrieval_tradeoff.png)

Hybrid BM25+TF-IDF лидирует на Recall@5 и расходует на 788 токенов/query меньше BM25. Pruned GraphRAG сохраняет близкое качество (Recall@5 0.7133, MRR@5 0.8191), но уступает hybrid по Recall на 0.0041 и использует на 244 токена больше. Значит этот извлекатель графа не превосходит lexical hybrid на данном split; цифры дают основание оставить hybrid baseline для этого набора. Один-hop expansion снижает и Recall, и качество ранжирования.

## Сжатие контекста

Query-aware sentence packing выбирает предложения из top-5 hybrid retrieval в бюджеты 128/256/512 токенов `cl100k_base`. Средний бюджет и средний overlap с gold evidence fact tokens соответственно: 126 / 0.314, 254 / 0.414, 510 / 0.507. Полный top-5 контекст: 11,479 токенов, overlap 0.846.

![Стоимость query-aware packing и сохранение evidence](figures/context_compression.png)

Сжатие примерно в 90/45/22 раза сохраняет 31/41/51% gold fact tokens. Это диагностическая lexical-retention метрика, а не оценка качества ответа. При бюджете 512 токенов packing сохраняет меньше evidence, чем полный контекст; этот tradeoff явно показан.

## Живые примеры и ограничения

`src/demo.py` запускает новый retrieval по вопросу, выводит top-5 документов, даты и выдержки, найденные двухшаговые article → entity ← article мосты и SVO relations с provenance. Для выбранных comparison и temporal примеров следует extractive двухисточниковый вывод: дата/сущности выбирают предложения только внутри top-10 найденных статей; эталонная метка используется отдельно только для аудита. Это прозрачный демонстрационный синтез, без LLM и без заявлений о качестве answer generation. Вручную проверяемые прогоны — в `results/live_comparison.log`, `results/live_temporal.log`, `results/live_null.log`; `results/demo.log` содержит combined запуск. В null-примере система по-прежнему возвращает кандидаты: надёжный null classifier не реализован и threshold curve не откалибрована на независимой выборке.

Графовая связь и общий entity помогают собрать несколько источников, но сами по себе не доказывают логический вывод. Rule-based синтез покрывает только два зафиксированных защитных примера; полноценная генерация ответа, ручная валидация triple extraction и независимая оценка требуют отдельного набора/эксперимента. Все показатели полного split и 80/20 post-hoc audit следует трактовать как exploratory.

Полная таблица требований и доказательств — в [requirements.md](requirements.md); метрики на каждый query и система — в `results/per_query.jsonl`, агрегаты — в `results/summary.json`.
