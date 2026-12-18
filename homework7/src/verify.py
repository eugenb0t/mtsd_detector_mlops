#!/usr/bin/env python3
"""Verify corpus, retrieval metrics, graph pruning, provenance, and live demos."""

import collections
import json
import re
from pathlib import Path

import tiktoken
from live_demo import load_engine, select_example

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = tiktoken.get_encoding("cl100k_base")
corpus = json.loads((ROOT / "data/corpus.json").read_text())
queries = json.loads((ROOT / "data/MultiHopRAG.json").read_text())
summary = json.loads((ROOT / "results/summary.json").read_text())
graph = json.loads((ROOT / "results/graph.json").read_text())
compact = json.loads((ROOT / "results/graph_compact.json").read_text())
index_stats = json.loads((ROOT / "results/graph_index_stats.json").read_text())
rows = [
    json.loads(line)
    for line in (ROOT / "results/per_query.jsonl").read_text().splitlines()
]
systems = (
    "BM25",
    "Hybrid_BM25_TFIDF",
    "GraphRAG_no_expansion",
    "GraphRAG_1hop",
    "GraphRAG_pruned",
)
assert len(corpus) == 609 and len(queries) == 2556
counts = collections.Counter(row["system"] for row in rows)
assert counts == {name: len(queries) for name in systems}, counts
assert summary["dataset"]["documents"] == len(corpus)
assert summary["dataset"]["queries"] == len(queries)
assert summary["dataset"]["token_estimator"].startswith("cl100k_base")
for system in systems:
    relevant = [
        row for row in rows if row["system"] == system and row["type"] != "null_query"
    ]
    for k in ("1", "3", "5", "10"):
        metrics = summary[system]["by_k"][k]
        for field in ("recall", "mrr", "hit", "mean_context_tokens"):
            row_field = "tokens" if field == "mean_context_tokens" else field
            value = sum(row["at_k"][k][row_field] for row in relevant) / len(relevant)
            assert abs(value - metrics[field]) < 1e-10, (
                system,
                k,
                field,
                value,
                metrics[field],
            )
    full_retention = sum(
        row["full_context_evidence_fact_token_recall"] or 0 for row in relevant
    ) / len(relevant)
    assert (
        abs(
            full_retention
            - summary[system]["mean_full_context_evidence_fact_token_recall"]
        )
        < 1e-10
    )

raw_graph = (ROOT / "results/graph.json").read_bytes()
raw_compact = (ROOT / "results/graph_compact.json").read_bytes()
word_tokens = len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", raw_graph.decode()))
compact_word_tokens = len(
    re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", raw_compact.decode())
)
assert graph["documents"] == len(corpus)
assert graph["schema"] == "entity-fact-svo-relations-v3"
assert graph["nlp_model"] == "en_core_web_sm 3.8.0"
assert graph["semantic_triple_edges"] > 0 and graph["edge_count"] == len(graph["edges"])
assert len(raw_graph) == graph["indexing_stats"]["serialized_graph_bytes"]
assert word_tokens == graph["indexing_stats"]["serialized_graph_regex_tokens"]
full_cl100k = len(TOKENIZER.encode_ordinary(raw_graph.decode()))
compact_cl100k = len(TOKENIZER.encode_ordinary(raw_compact.decode()))
assert len(raw_graph) == index_stats["full_graph_bytes"]
assert len(raw_compact) == index_stats["compact_graph_bytes"]
assert full_cl100k == index_stats["full_graph_cl100k_tokens"]
assert compact_cl100k == index_stats["compact_graph_cl100k_tokens"]
assert compact_word_tokens == index_stats["compact_graph_regex_word_tokens"]
assert compact["schema"] == "compact-graph-rag-index-v1"
assert index_stats["cl100k_token_reduction_fraction"] > 0.9
assert len(compact["entities"]) == index_stats["compact_entities"]
assert len(compact["facts"]) == index_stats["compact_facts"]
assert len(compact["mentions"]) == index_stats["compact_mentions"]
assert len(compact["triples"]) == index_stats["compact_triples"]
assert all(
    0 <= entity < len(compact["entities"]) and 0 <= fact < len(compact["facts"])
    for entity, fact in compact["mentions"]
)
for subject, predicate, object_, provenance in compact["triples"]:
    assert 0 <= subject < len(compact["entities"]) and 0 <= object_ < len(
        compact["entities"]
    )
    assert 0 <= predicate < len(compact["predicates"]) and provenance
    assert all(0 <= fact < len(compact["facts"]) for fact in provenance)

split = json.loads((ROOT / "results/posthoc_split_audit.json").read_text())
assert split["validation_queries"] + split["diagnostic_test_queries"] == len(queries)
assert set(split["systems"]) == set(systems)
assert "not an independent holdout" in split["notice"]
for name in ("retrieval_tradeoff.png", "context_compression.png", "graph_example.png"):
    assert (ROOT / "figures" / name).stat().st_size > 10000, name
visual = json.loads((ROOT / "results/graph_example.json").read_text())
assert visual["shared_entity"] == "Flexport"
assert len([node for node in visual["nodes"] if node["kind"] == "document"]) == 2
assert len([node for node in visual["nodes"] if node["kind"] == "fact"]) == 2
visual_nodes = {node["id"]: node for node in visual["nodes"]}
for edge in visual["edges"]:
    if edge["relation"] == "mentioned_in":
        assert visual_nodes[edge["source"]]["kind"] == "entity"
        assert visual_nodes[edge["target"]]["kind"] == "fact"

# Run the three defense examples through the live engine and compare ranks.
live_docs, live_queries, _, _, _, _, _, _, _, retrieve = load_engine()
for kind in ("comparison_query", "temporal_query", "null_query"):
    example = select_example(live_queries, kind)
    query_index = live_queries.index(example)
    live_rank = retrieve(example["query"])[0][:10]
    result_row = rows[systems.index("GraphRAG_pruned") * len(queries) + query_index]
    assert live_rank == result_row["retrieved"][:10], (
        kind,
        live_rank,
        result_row["retrieved"][:10],
    )
    live_log = (
        ROOT / "results" / f"live_{kind.removesuffix('_query')}.log"
    ).read_text()
    assert example["query"] in live_log and "GraphRAG top documents" in live_log
    assert "Dataset reference (not used by retrieval)" in live_log
    if kind in ("comparison_query", "temporal_query"):
        assert (
            "Extractive multi-hop synthesis (retrieved facts only; no LLM)" in live_log
        )
        synthesis, reference = live_log.split(
            "Dataset reference (not used by retrieval):", 1
        )
        assert (
            "Extractive multi-hop synthesis (retrieved facts only; no LLM)" in synthesis
        )
        assert "Conclusion:" in synthesis
        assert "Answer:" not in synthesis
        if kind == "comparison_query":
            assert (
                "heartbroken with grief" in synthesis
                and "lead-up to Princess Diana’s fatal Paris car crash" in synthesis
            )
        else:
            assert (
                "deeply concerning" in synthesis
                and "took back the CEO title" in synthesis
            )
        assert "Answer:" in reference
assert "Null caution" in (ROOT / "results/live_null.log").read_text()
assert (ROOT / "results/demo.log").stat().st_size > 0
print(
    f"PASS corpus={len(corpus)} queries={len(queries)} rows={len(rows)} "
    f"systems={len(systems)} live_demos=3"
)
print(
    f"PASS graph={graph['schema']} svo_edges={graph['semantic_triple_edges']} "
    f"full_cl100k={full_cl100k} compact_cl100k={compact_cl100k} "
    f"reduction={index_stats['cl100k_token_reduction_fraction']:.1%}"
)
