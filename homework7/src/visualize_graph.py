#!/usr/bin/env python3
"""Render an inspectable GraphRAG evidence subgraph from live retrieval."""

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from live_demo import load_engine, select_example, tok
from matplotlib.patches import Ellipse, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]


def main():
    (
        docs,
        queries,
        index,
        _,
        facts,
        entities,
        predicates,
        relation_facts,
        doc_entities,
        retrieve,
    ) = load_engine()
    example = select_example(queries, "temporal_query")
    ranked, _, qentities, qwords = retrieve(example["query"])
    title_to_id = {doc["title"]: i for i, doc in enumerate(docs)}
    evidence_ids = {
        title_to_id[item["title"]]
        for item in example["evidence_list"]
        if item["title"] in title_to_id
    }
    selected_docs = [doc_id for doc_id in ranked[:10] if doc_id in evidence_ids]
    selected_docs.sort(key=lambda i: docs[i].get("published_at", ""))
    if len(selected_docs) < 2:
        raise RuntimeError(
            "Live retrieval found only "
            f"{len(selected_docs)} of the two evidence articles in top-10"
        )
    bridge_ids = set.intersection(
        *(doc_entities[doc_id] for doc_id in selected_docs[:2])
    )
    bridge_ids = [
        entity_id for entity_id in bridge_ids if set(tok(entities[entity_id])) & qwords
    ]
    if not bridge_ids:
        raise RuntimeError(
            "No question-linked graph entity bridges the retrieved evidence articles"
        )
    bridge = sorted(bridge_ids, key=lambda e: entities[e].casefold())[0]

    records = {
        "query": example["query"],
        "retrieval": (
            "live GraphRAG_pruned rerank; top-10 evidence articles selected "
            "for this illustrative view"
        ),
        "shared_entity": entities[bridge],
        "nodes": [],
        "edges": [],
    }
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    colors = {"document": "#e8eef8", "fact": "#fff4d6", "entity": "#d9f0e2"}
    rows = [0.72, 0.25]
    for row_index, doc_id in enumerate(selected_docs[:2]):
        doc = docs[doc_id]
        x_doc, x_fact = 0.04, 0.32
        y = rows[row_index]
        doc_node = f"doc_{doc_id}"
        ax.add_patch(
            FancyBboxPatch(
                (x_doc, y - 0.11),
                0.25,
                0.22,
                boxstyle="round,pad=0.012",
                facecolor=colors["document"],
                edgecolor="#52677f",
                linewidth=1.5,
            )
        )
        ax.text(
            x_doc + 0.012,
            y + 0.07,
            f"ARTICLE · {doc.get('published_at', '')[:10]}",
            fontsize=9,
            weight="bold",
            color="#34445a",
        )
        ax.text(
            x_doc + 0.012,
            y + 0.015,
            textwrap.fill(doc["title"], width=38),
            fontsize=8.5,
            va="center",
        )
        ax.text(
            x_doc + 0.012,
            y - 0.075,
            f"retrieval rank {ranked.index(doc_id) + 1} · {doc.get('source', '')}",
            fontsize=8,
            color="#52677f",
        )
        records["nodes"].append(
            {
                "id": doc_node,
                "kind": "document",
                "title": doc["title"],
                "published_at": doc.get("published_at"),
            }
        )

        # Pick an exact source sentence that contains the graph bridge entity.
        mention_fact_ids = {
            fact_id
            for entity_id, fact_id in index["mentions"]
            if entity_id == bridge and facts[fact_id][0] == doc_id
        }
        if not mention_fact_ids:
            raise RuntimeError(
                f"Bridge entity {entities[bridge]!r} has no mention provenance "
                f"in {doc['title']!r}"
            )
        mention_fact = max(
            mention_fact_ids, key=lambda f: len(set(tok(facts[f][3])) & qwords)
        )
        relation_candidates = []
        key_people = {"clark", "petersen"}
        for (subject, predicate_id, object_), fact_ids in relation_facts.items():
            for fact_id in fact_ids:
                if facts[fact_id][0] == doc_id and fact_id in mention_fact_ids:
                    endpoint_overlap = len(
                        (set(tok(entities[subject])) | set(tok(entities[object_])))
                        & qwords
                    )
                    endpoints = set(tok(entities[subject])) | set(
                        tok(entities[object_])
                    )
                    person_anchor = len(endpoints & key_people)
                    event_relation = int(
                        predicates[predicate_id]
                        in {"make", "spend", "take", "fire", "cut"}
                    )
                    if person_anchor:
                        relation_candidates.append(
                            (
                                person_anchor,
                                event_relation,
                                endpoint_overlap,
                                subject,
                                predicate_id,
                                object_,
                                fact_id,
                            )
                        )
        relation_candidates.sort(reverse=True)
        relation_text = ""
        if relation_candidates:
            _, _, _, subject, predicate_id, object_, _ = relation_candidates[0]
            relation_text = (
                f"SVO in article: {entities[subject]} —{predicates[predicate_id]}→ "
                f"{entities[object_]}"
            )
        visual_fact = (
            relation_candidates[0][-1] if relation_candidates else mention_fact
        )
        fact = facts[visual_fact]
        fact_node = f"fact_{visual_fact}"
        ax.add_patch(
            FancyBboxPatch(
                (x_fact, y - 0.14),
                0.40,
                0.28,
                boxstyle="round,pad=0.012",
                facecolor=colors["fact"],
                edgecolor="#9a7b35",
                linewidth=1.3,
            )
        )
        ax.text(
            x_fact + 0.014,
            y + 0.095,
            textwrap.fill(
                f"FACT · {relation_text or 'entity mention evidence'}", width=72
            ),
            fontsize=8.5,
            weight="bold",
            color="#735a22",
            va="top",
        )
        sentence = fact[3]
        ax.text(
            x_fact + 0.014,
            y + 0.015,
            textwrap.fill(
                sentence[:220] + ("…" if len(sentence) > 220 else ""), width=72
            ),
            fontsize=8,
            va="center",
        )
        ax.text(
            x_fact + 0.014,
            y - 0.105,
            f"source_id={doc_id} · sentence_id={fact[1]} · {doc.get('url', '')[:48]}",
            fontsize=7,
            color="#735a22",
        )
        records["nodes"].append(
            {
                "id": fact_node,
                "kind": "fact",
                "source_id": doc_id,
                "sentence_id": fact[1],
                "text": sentence,
                "svo": relation_text,
            }
        )
        ax.annotate(
            "",
            xy=(x_fact, y),
            xytext=(x_doc + 0.25, y),
            arrowprops={"arrowstyle": "-|>", "color": "#52677f", "lw": 1.4},
        )
        records["edges"].append(
            {"source": doc_node, "target": fact_node, "relation": "source_id"}
        )
        ax.annotate(
            "",
            xy=(x_fact + 0.40, y),
            xytext=(0.76, 0.5),
            arrowprops={"arrowstyle": "-|>", "color": "#277249", "lw": 1.5},
        )
        records["edges"].append(
            {
                "source": f"entity_{bridge}",
                "target": fact_node,
                "relation": "mentioned_in",
            }
        )

    ax.add_patch(
        Ellipse(
            (0.87, 0.5),
            0.20,
            0.14,
            facecolor=colors["entity"],
            edgecolor="#277249",
            linewidth=2,
        )
    )
    ax.text(
        0.87,
        0.5,
        f"ENTITY\n{entities[bridge]}",
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
        color="#205b3b",
    )
    records["nodes"].append(
        {"id": f"entity_{bridge}", "kind": "entity", "label": entities[bridge]}
    )
    ax.text(
        0.5,
        0.96,
        "Retrieved evidence subgraph for a temporal multi-hop query",
        ha="center",
        fontsize=16,
        weight="bold",
    )
    ax.text(
        0.5,
        0.905,
        "Fact provenance comes from source_id/sentence_id; shared entity is a "
        "retrieval bridge, not proof of causal relation",
        ha="center",
        fontsize=10,
        color="#475569",
    )
    ax.text(
        0.5,
        0.075,
        "Blue: article → fact (source_id) · Green: entity → fact (mentioned_in)",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    ax.text(
        0.5,
        0.035,
        "Compact index: entity–fact mentions + normalized SVO triples; "
        "article–entity links derive from fact mentions",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout()
    fig.savefig(ROOT / "figures/graph_example.png", dpi=180, bbox_inches="tight")
    (ROOT / "results/graph_example.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"wrote graph_example.png with entity={entities[bridge]!r}, "
        f"evidence_docs={selected_docs[:2]}"
    )


if __name__ == "__main__":
    main()
