# GraphRAG для MultiHopRAG: качество retrieval и расход токенов

## Цель и данные

По заданию [GraphRAG](https://docs.google.com/document/d/1lzjk4eobDOzlGId5JFCbT2Scc3go9it1C1hIYLLtG1E/edit?usp=sharing) построен граф знаний для 609 статей MultiHopRAG и проведено сравнение retrieval-систем на inference, comparison, temporal и null queries. Корпус содержит 2,556 запросов: 816 inference, 856 comparison, 583 temporal, 301 null. Поскольку официальный набор запросов полностью участвовал в ходе разработки, все его метрики являются exploratory. Официальная карточка датасета показывает один split `train` на 2,556 примеров; post-hoc 80/20 audit приведён для диагностики и не является независимым holdout ([Hugging Face](https://huggingface.co/datasets/yixuantt/MultiHopRAG), [репозиторий MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG#evaluation)).

Для отвечаемых запросов оцениваются Recall@k, MRR@k и Hit@k при k=1,3,5,10 относительно gold evidence-документов. 301 null query не имеют evidence в корпусе, поэтому retrieval recall для них не определён; score-threshold curves приведены отдельно в `results/summary.json`. Число контекстных токенов — сумма `cl100k_base` для title+body возвращённых документов. В подсчёт не включены вопрос и system prompt.

## Граф знаний

Полный provenance-граф `entity-fact-svo-relations-v3` построен по телам статей. Каждое предложение с entity mention становится fact node и хранит `source_id`, `sentence_id`, URL, дату публикации, даты из текста и исходное предложение. Regex shallow IE извлекает entity spans; spaCy `en_core_web_sm` 3.8.0 извлекает dependency subject–verb lemma–object (SVO) triples. В полном графе 56,730 entity nodes, 41,896 fact nodes, 30,332 semantic SVO-рёбер, 113,369 mention-рёбер, 60,986 поверхностных predicate-рёбер и 814,685 производных co-occurrence рёбер. Автоматические triples не проходили ручную проверку и могут иметь шумные границы сущностей/аргументов.

![Пример подграфа из извлечённых статей с датой, SVO и provenance](figures/graph_example.png)

Для демонстрации retrieval использует compact индекс, сформированный `src/prune_graph.py`. Он нормализует дублирующиеся entity labels, удаляет entity hubs, шумные surface predicates и materialized co-occurrence edges, схлопывает SVO relations и одинаковые факты внутри статьи, сохраняя ссылки на supporting facts. Связи article–entity строятся по упоминаниям в fact nodes.

| Индекс | JSON, байт | `cl100k_base` токенов |
|---|---:|---:|
| Полный provenance-граф | 127,139,324 | 39,342,860 |
| Pruned compact индекс | 10,314,980 | 3,250,306 |
| Сокращение | 91.9% | 91.7% |

Токенизатор `cl100k_base` — общий измерительный proxy; отдельная модель генерации для работы не задана. Статистика и количества удалённых/схлопнутых сущностей, фактов и рёбер сохранены в `results/graph_index_stats.json`.

## Сравнение retrieval-систем

Сравниваются BM25 (k1=1.5, b=0.75), hybrid RRF BM25 + sparse TF-IDF cosine, GraphRAG relation rerank, 1-hop GraphRAG и GraphRAG на compact pruned индексе. Системы используют один датасет и одно правило подсчёта evidence. Compact GraphRAG поднимает hybrid-кандидаты и использует в ранжировании совпадения entity и нормализованных SVO predicates.

| Система | Recall@5 | MRR@5 | Hit@5 | Средний контекст, cl100k tokens/query |
|---|---:|---:|---:|---:|
| BM25 | 0.7112 | 0.8120 | 0.9694 | 12,267 |
| Hybrid BM25+TF-IDF | **0.7174** | **0.8251** | **0.9783** | **11,479** |
| GraphRAG relation rerank | 0.7107 | 0.8181 | 0.9752 | 11,835 |
| GraphRAG 1-hop | 0.6395 | 0.6749 | 0.9282 | 15,524 |
| GraphRAG pruned | 0.7133 | 0.8191 | 0.9765 | 11,723 |

![Recall@k и токены на запрос; пунктир — Pareto frontier](figures/retrieval_tradeoff.png)

Hybrid BM25+TF-IDF имеет наибольшие Recall@5 и MRR@5 при наименьшем среднем контексте среди пяти вариантов на k=5. По сравнению с BM25 он повышает Recall на 0.0062 и снижает контекст на 788 токенов/query. Pruned GraphRAG близок к hybrid: его Recall@5 ниже на 0.0041, а контекст выше на 244 токена/query. Это количественно показывает, что на этом наборе более сложный графовый сигнал не даёт выигрыша; hybrid — рациональный retrieval выбор для данного benchmark. 1-hop expansion снижает Recall и MRR и заметно расширяет контекст.

### Recall@5 по типам

| Тип | BM25 | Hybrid | Graph relation | Graph 1-hop | Graph pruned |
|---|---:|---:|---:|---:|---:|
| comparison | 0.7683 | 0.7755 | 0.7685 | 0.6750 | 0.7710 |
| inference | 0.6223 | 0.6306 | 0.6238 | 0.5928 | 0.6255 |
| temporal | 0.7519 | 0.7536 | 0.7476 | 0.6527 | 0.7513 |

## Сжатие контекста

Query-aware sentence packing отбирает из hybrid top-5 целые предложения по overlap с вопросом и ограничивает контекст бюджетом 128, 256 или 512 `cl100k_base` токенов. Для сравнения рассчитано среднее lexical overlap токенов gold evidence fact с упакованным контекстом и с полными top-5 документами.

| Контекст | Средний расход | Сохранение gold fact tokens |
|---|---:|---:|
| Упаковка, бюджет 128 | 126 | 0.314 |
| Упаковка, бюджет 256 | 254 | 0.414 |
| Упаковка, бюджет 512 | 510 | 0.507 |
| Полный hybrid top-5 | 11,479 | 0.846 |

![Стоимость query-aware packing и сохранение evidence](figures/context_compression.png)

При 128/256/512 токенах контекст уменьшается примерно в 91/45/23 раза относительно top-5, сохраняя 31/41/51% gold fact tokens. Это диагностический evidence overlap, а не answer-level accuracy. Результат показывает прямой tradeoff между бюджетом и сохранностью доказательств, не утверждая, что сжатые ответы столь же качественны.

## Живые comparison, temporal и null примеры

`src/demo.py` каждый раз строит индекс из compact graph и корпуса, принимает встроенный пример или произвольный `--query`, повторно выполняет hybrid + GraphRAG ranking, показывает top-5 источников и evidence excerpts. Также выводятся двухшаговые article → entity ← article мосты и SVO relations с исходными предложениями. Для выбранных comparison и temporal примеров формируется ограниченный rule-based extractive вывод: предложения выбираются только среди фактов top-10 retrieval по датам и сущностям вопроса; эталонный ответ для синтеза не читается. Это демонстрация multi-hop evidence chain, а не LLM-генерация и не answer-quality оценка. В `results/live_comparison.log` и `results/live_temporal.log` показаны эти два отвечаемых запроса, в `results/live_null.log` — null query. Эти прогоны не читают `per_query.jsonl`; их top-10 проверяется в `src/verify.py` на совпадение с сохранённым benchmark ranking.

Для null query retriever всё равно возвращает документы; демонстрация явно показывает это как false positives. Текущая score-threshold curve не даёт надёжного рабочего порога и не калибровалась на независимом наборе, поэтому классификатор отсутствия ответа не заявляется.

## Выводы и ограничения

На полном официальном split hybrid BM25+TF-IDF обеспечивает лучший retrieval score и меньший расход контекста, чем реализованные графовые варианты. Прuning уменьшает индекс примерно на 91.7% токенов и сохраняет provenance для извлечённых связей; при этом graph-ranked retrieval немного уступает hybrid. На защите это можно обосновать числами, как разрешает задание.

Ограничения эксперимента: весь официальный query set участвовал в разработке; локальный разрез post-hoc и не является holdout. SVO — эвристический shallow parse без ручной проверки. Общий entity bridge помогает найти несколько статей, но сам по себе не доказывает логический/причинный вывод. Rule-based синтез покрывает только два зафиксированных защитных примера; генерация LLM и answer quality не оцениваются. Sentence packing измеряет overlap с gold facts, а не качество ответов. Метрики и результаты по каждому запросу лежат в `results/summary.json` и `results/per_query.jsonl`; воспроизводимый checklist — `requirements.md`.

## Источник

Tang, Y. & Yang, Y. (2024). *MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries*. [Dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG); [paper](https://arxiv.org/abs/2401.15391).
