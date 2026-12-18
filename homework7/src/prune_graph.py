#!/usr/bin/env python3
"""Create a deduplicated, hub-pruned GraphRAG index with preserved provenance."""

import collections
import json
import re
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = tiktoken.get_encoding("cl100k_base")
ENTITY_STOP = {
    "the",
    "this",
    "that",
    "they",
    "them",
    "and",
    "but",
    "there",
    "here",
    "you",
    "we",
    "it",
    "he",
    "she",
    "her",
    "him",
    "his",
    "their",
    "our",
    "my",
    "your",
    "us",
    "all",
}
WORD = re.compile(r"\s+")


def compact_graph(graph: dict) -> tuple[dict, dict]:
    nodes = graph["nodes"]
    raw_entities = {
        node["id"]: node["label"] for node in nodes if node["type"] == "entity"
    }
    raw_facts = {node["id"]: node for node in nodes if node["type"] == "fact"}

    # Entity IDs are canonicalized by normalized label. Corpus-level document hubs
    # and generic function-word spans are pruned from the query-time index.
    label_to_canonical = {}
    entity_labels = []
    entity_index = {}
    for entity_id, label in raw_entities.items():
        canonical = WORD.sub(" ", label.casefold()).strip(" .,'’\"-_")
        if canonical not in label_to_canonical:
            label_to_canonical[canonical] = len(entity_labels)
            entity_labels.append(label.strip())
        entity_index[entity_id] = label_to_canonical[canonical]

    mention_pairs = set()
    entity_documents = collections.defaultdict(set)
    for edge in graph["edges"]:
        if (
            edge["relation"] == "mentioned_in"
            and edge["source"] in entity_index
            and edge["target"] in raw_facts
        ):
            ei = entity_index[edge["source"]]
            fi = edge["target"]
            di = raw_facts[fi]["source_id"]
            mention_pairs.add((ei, fi))
            entity_documents[ei].add(di)

    hub_limit = 30
    pruned_entities = {
        ei
        for ei, label in enumerate(entity_labels)
        if len(entity_documents[ei]) > hub_limit
        or label.casefold().strip(" .,'’\"-") in ENTITY_STOP
    }

    doc_ids = sorted({fact["source_id"] for fact in raw_facts.values()})
    docs = json.loads((ROOT / "data/corpus.json").read_text())
    compact_docs = [
        [docs[di]["title"], docs[di].get("url", ""), docs[di].get("published_at", "")]
        for di in doc_ids
    ]
    doc_index = {di: i for i, di in enumerate(doc_ids)}

    # Deduplicate identical sentences only within a source article. The compact
    # fact keeps one sentence ID and still carries its article provenance.
    fact_rows = []
    fact_index = {}
    seen_fact = {}
    dedup_fact_count = 0
    for fact_id, fact in raw_facts.items():
        sentence = WORD.sub(" ", fact["text"]).strip()
        key = (fact["source_id"], sentence.casefold())
        if key in seen_fact:
            fact_index[fact_id] = seen_fact[key]
            dedup_fact_count += 1
            continue
        ci = len(fact_rows)
        seen_fact[key] = ci
        fact_index[fact_id] = ci
        fact_rows.append(
            [
                doc_index[fact["source_id"]],
                fact.get("sentence_id", -1),
                fact.get("published_at", ""),
                fact["text"],
            ]
        )

    compact_mentions = set()
    for ei, raw_fid in mention_pairs:
        if ei not in pruned_entities:
            compact_mentions.add((ei, fact_index[raw_fid]))

    # Normalize and deduplicate SVO relations. A relation stores all supporting
    # sentence IDs, so provenance survives edge deduplication.
    predicate_ids = {}
    predicates = []
    triples = {}
    for edge in graph["edges"]:
        if edge["relation"] != "semantic_triple":
            continue
        raw_subject, raw_object = edge["source"], edge["target"]
        if raw_subject not in entity_index or raw_object not in entity_index:
            continue
        subject = entity_index[raw_subject]
        object_ = entity_index[raw_object]
        if subject in pruned_entities or object_ in pruned_entities:
            continue
        predicate = edge["predicate"].casefold()
        if predicate not in predicate_ids:
            predicate_ids[predicate] = len(predicates)
            predicates.append(predicate)
        fact_id = fact_index[edge["evidence_fact"]]
        key = (subject, predicate_ids[predicate], object_)
        triples.setdefault(key, set()).add(fact_id)

    compact = {
        "schema": "compact-graph-rag-index-v1",
        "tokenizer": "cl100k_base",
        "pruning": {
            "entity_document_hub_limit": hub_limit,
            "generic_entity_labels_removed": len(ENTITY_STOP),
            "surface_predicate_edges_removed": True,
            "derived_co_occurrence_edges_removed": True,
        },
        "documents": compact_docs,
        "entities": [
            label for ei, label in enumerate(entity_labels) if ei not in pruned_entities
        ],
        "facts": fact_rows,
        "mentions": [list(pair) for pair in sorted(compact_mentions)],
        "predicates": predicates,
        "triples": [
            [s, p, o, sorted(fact_ids)]
            for (s, p, o), fact_ids in sorted(triples.items())
        ],
    }
    # Remap entity IDs after pruning while preserving stable ordering.
    kept = [ei for ei in range(len(entity_labels)) if ei not in pruned_entities]
    remap = {old: new for new, old in enumerate(kept)}
    compact["mentions"] = [[remap[e], f] for e, f in compact["mentions"]]
    compact["triples"] = [
        [remap[s], p, remap[o], fs] for s, p, o, fs in compact["triples"]
    ]

    stats = {
        "full_schema": graph["schema"],
        "tokenizer": "cl100k_base",
        "full_graph_bytes": (ROOT / "results/graph.json").stat().st_size,
        "full_graph_regex_word_tokens": graph["indexing_stats"][
            "serialized_graph_regex_tokens"
        ],
        "full_graph_cl100k_tokens": len(
            TOKENIZER.encode_ordinary((ROOT / "results/graph.json").read_text())
        ),
        "full_entity_nodes": graph["entity_nodes"],
        "full_fact_nodes": graph["fact_nodes"],
        "full_mentions": sum(
            edge["relation"] == "mentioned_in" for edge in graph["edges"]
        ),
        "full_svo_edges": graph["semantic_triple_edges"],
        "full_surface_predicate_edges": sum(
            edge["relation"] == "surface_predicate" for edge in graph["edges"]
        ),
        "full_derived_co_occurrence_edges": sum(
            edge["relation"] == "co_occurs" for edge in graph["edges"]
        ),
        "canonical_entities_before_pruning": len(
            set(
                WORD.sub(" ", label.casefold()).strip(" .,'’\"-_")
                for label in raw_entities.values()
            )
        ),
        "compact_entities": len(compact["entities"]),
        "compact_facts": len(compact["facts"]),
        "compact_mentions": len(compact["mentions"]),
        "compact_triples": len(compact["triples"]),
        "deduplicated_sentence_facts": dedup_fact_count,
        "pruned_entities": len(pruned_entities),
    }
    return compact, stats


def main() -> None:
    graph = json.loads((ROOT / "results/graph.json").read_text())
    compact, stats = compact_graph(graph)
    target = ROOT / "results/graph_compact.json"
    target.write_text(
        json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    compact_text = target.read_text()
    stats.update(
        {
            "compact_graph_bytes": target.stat().st_size,
            "compact_graph_cl100k_tokens": len(TOKENIZER.encode_ordinary(compact_text)),
            "compact_graph_regex_word_tokens": len(
                re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", compact_text)
            ),
        }
    )
    stats["byte_reduction_fraction"] = (
        1 - stats["compact_graph_bytes"] / stats["full_graph_bytes"]
    )
    stats["cl100k_token_reduction_fraction"] = (
        1 - stats["compact_graph_cl100k_tokens"] / stats["full_graph_cl100k_tokens"]
    )
    (ROOT / "results/graph_index_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
