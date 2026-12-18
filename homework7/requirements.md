# ДЗ 7 — проверочный список требований

Основной источник требований: [практическая работа GraphRAG](https://docs.google.com/document/d/1lzjk4eobDOzlGId5JFCbT2Scc3go9it1C1hIYLLtG1E/edit?usp=sharing), раздел «Практическая работа: GraphRAG».

| Требование задания | Свидетельство | Итоговая проверка |
|---|---|---|
| Корпус из 609 статей; построить по нему граф знаний | `data/corpus.json`, `results/graph.json`, `src/build_graph.py` | `src/verify.py` проверяет 609 статей, schema, nodes, relations, provenance и число semantic SVO-рёбер |
| Оценить inference/comparison/temporal/null queries из MultiHopRAG | `data/MultiHopRAG.json`, `results/per_query.jsonl`, `results/summary.json` | 2,556 запросов (816/856/583/301), 5 retrieval-систем, все query rows проверяются агрегированием в `src/verify.py` |
| Показать сущности, связи, хранение и индексные токены | `figures/graph_example.png`, `results/graph_example.json`, полный и compact JSON-графы, `results/graph_index_stats.json` | Верификатор проверяет типы/направления визуальных рёбер и полный/compact token/byte counts; визуальный файл проверен отдельно |
| Прогнать comparison, temporal и null примеры вживую | `src/demo.py`, `src/live_demo.py`, `results/live_comparison.log`, `results/live_temporal.log`, `results/live_null.log` | CLI вычисляет ранжирование заново по compact индексу; `src/verify.py` сверяет top-10 трёх примеров с результатами полного benchmark. Comparison/temporal показывают rule-based extractive вывод по двум найденным источникам; null-пример показывает ложные кандидаты и отсутствие надёжного abstention |
| Сравнить baseline RAG с GraphRAG: retrieval score vs средний расход токенов/query | `figures/retrieval_tradeoff.png`, `results/summary.json`, `report.md` | Показаны BM25, hybrid, relation rerank, 1-hop и pruned GraphRAG; график строится из сводных чисел и содержит Pareto frontier |
| Обосновать hybrid search или его избыточность | `src/benchmark.py`, `results/per_query.jsonl`, таблицы в `report.md` | Hybrid BM25+TF-IDF лучший по Recall@5/MRR@5/Hit@5 и контексту; GraphRAG собран и измерен, но не улучшает hybrid на этом split |
| Оптимизировать tokens индекса или сжатие контекста | `src/prune_graph.py`, `results/graph_compact.json`, `results/graph_index_stats.json`, `figures/context_compression.png` | Compact index сокращён на 91.7% cl100k tokens с сохранением provenance; sentence packing измерен на 128/256/512 tokens с evidence-token overlap |
| Оформить выводы и воспроизводимый запуск | `report.md`, `README.md`, `src/*.py`, `results/summary.json` | Команды в README повторно собирают граф, индекс, benchmark, figures, demos и audit; `src/verify.py` завершает pipeline проверкой артефактов |

## Интерпретация оценки

Официальная карточка MultiHopRAG показывает один split `train` на 2,556 запросов. Все опубликованные вопросы участвовали в ходе разработки, поэтому полный результат и приложенный stable 80/20 split являются exploratory; последний не служит независимым holdout. SVO extractor — shallow dependency parse без ручной precision-оценки. Для двух защитных multi-hop примеров реализован ограниченный rule-based extractive синтез из retrieval facts; это не LLM и не answer-quality оценка. Sentence packing оценивается по lexical overlap с gold evidence facts, а не по answer quality. Эти границы отражены в отчёте и не маскируют отрицательный результат GraphRAG против hybrid baseline.

Внешние источники: [MultiHopRAG dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG), [официальный репозиторий](https://github.com/yixuantt/MultiHop-RAG#evaluation), Tang & Yang (2024), [статья](https://arxiv.org/abs/2401.15391).
