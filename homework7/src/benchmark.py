#!/usr/bin/env python3
"""Deterministic local retrieval benchmark for MultiHopRAG."""

import collections
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import tiktoken

ROOT = Path(__file__).resolve().parents[1]
ENCODER = tiktoken.get_encoding("cl100k_base")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:['’-][a-z0-9]+)?", re.I)
STOP = set(
    "the a an and or but is are was were be been being to of in on for with by "
    "from as at that this it its who what which when where how did do does has "
    "have had into about than both reported".split()
)


def tok(s):
    return [
        x.lower().replace("’", "'")
        for x in TOKEN_RE.findall(s)
        if x.lower() not in STOP
    ]


def main():
    docs = json.loads((ROOT / "data/corpus.json").read_text())
    qs = json.loads((ROOT / "data/MultiHopRAG.json").read_text())
    ids = {d["title"]: i for i, d in enumerate(docs)}
    texts = [d["title"] + " " + d["body"] for d in docs]
    terms = [tok(x) for x in texts]
    N = len(docs)
    sentence_cache = []
    context_token_counts = []
    for d in docs:
        ss = re.split(r"(?<=[.!?])\s+", d["body"])
        sentence_cache.append(
            [
                (s, tok(s), len(ENCODER.encode_ordinary(s)))
                for s in ss
                if len(tok(s)) >= 5
            ]
        )
    context_token_counts = [len(ENCODER.encode_ordinary(text)) for text in texts]
    df = collections.Counter(w for ts in terms for w in set(ts))
    avg = sum(map(len, terms)) / N
    postings = collections.defaultdict(list)
    for i, ts in enumerate(terms):
        tf = collections.Counter(ts)
        for w, n in tf.items():
            postings[w].append((i, n))
    # Sparse TF-IDF document vectors; cosine is the semantic-style proxy.
    tfidf = []
    norms = []
    tfidf_postings = collections.defaultdict(list)
    for di, ts in enumerate(terms):
        tf = collections.Counter(ts)
        row = {
            w: (1 + math.log(n)) * math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            for w, n in tf.items()
        }
        norm = math.sqrt(sum(v * v for v in row.values()))
        tfidf.append({w: v / norm for w, v in row.items()} if norm else {})
        norms.append(norm)
        if norm:
            for w, v in tfidf[-1].items():
                tfidf_postings[w].append((di, v))
    # Load the separately built graph with source provenance.
    graph = json.loads((ROOT / "results/graph.json").read_text())
    entity_labels = {
        n["id"]: n["label"] for n in graph["nodes"] if n["type"] == "entity"
    }
    fact_doc = {n["id"]: n["source_id"] for n in graph["nodes"] if n["type"] == "fact"}
    ent_docs = collections.defaultdict(set)
    doc_ents = [set() for _ in docs]
    relation_docs = collections.defaultdict(set)
    for edge in graph["edges"]:
        if edge["relation"] == "mentioned_in" and edge["source"] in entity_labels:
            ent = entity_labels[edge["source"]].lower()
            di = fact_doc.get(edge["target"])
            if di is not None:
                ent_docs[ent].add(di)
                doc_ents[di].add(ent)
        elif edge["relation"] in {"surface_predicate", "semantic_triple"}:
            for w in set(tok(edge.get("predicate", ""))):
                if len(w) > 2:
                    relation_docs[w].add(edge["source_id"])
    doc_neighbors = [collections.Counter() for _ in docs]
    for _entity, ds in ent_docs.items():
        if len(ds) > 1 and len(ds) <= 30:
            weight = 1 / math.sqrt(len(ds))
            for i in ds:
                for j in ds:
                    if i != j:
                        doc_neighbors[i][j] += weight
    entity_token_index = collections.defaultdict(set)
    for e in ent_docs:
        for w in set(tok(e)):
            if len(w) > 2:
                entity_token_index[w].add(e)
    compact = json.loads((ROOT / "results/graph_compact.json").read_text())
    compact_facts = compact["facts"]
    compact_entities = compact["entities"]
    compact_predicates = compact["predicates"]
    compact_entity_docs = collections.defaultdict(set)
    compact_relation_docs = collections.defaultdict(set)
    for entity_id, fact_id in compact["mentions"]:
        compact_entity_docs[entity_id].add(compact_facts[fact_id][0])
    compact_entity_token_index = collections.defaultdict(set)
    for entity_id, label in enumerate(compact_entities):
        if len(compact_entity_docs[entity_id]) <= 30:
            for w in set(tok(label)):
                if len(w) > 2:
                    compact_entity_token_index[w].add(entity_id)
    for _subject, predicate_id, _object, fact_ids in compact["triples"]:
        for w in set(tok(compact_predicates[predicate_id])):
            compact_relation_docs[w].update(compact_facts[fid][0] for fid in fact_ids)

    def bm25(query, with_scores=False):
        q = tok(query)
        scores = collections.defaultdict(float)
        k1 = 1.5
        b = 0.75
        for w in q:
            idf = math.log(1 + (N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
            for i, tf in postings.get(w, []):
                scores[i] += (
                    idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(terms[i]) / avg))
                )
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        return (ranked, scores) if with_scores else ranked

    def graph_rank(query, expand=True):
        """Retrieve with BM25 seeds, entity overlap, and optional 1-hop expansion."""
        _, base_scores = hybrid(query)
        qtokens = set(tok(query))
        qents = (
            set().union(*(entity_token_index[w] for w in qtokens)) if qtokens else set()
        )
        lexical = base_scores
        scores = collections.defaultdict(float)
        for i, s in lexical.items():
            scores[i] += s
        # Entity matches provide interpretable graph features; IDF tempers hubs.
        direct = collections.Counter()
        for e in qents:
            idf = 1 / math.log(2 + len(ent_docs[e]))
            for i in ent_docs[e]:
                direct[i] += idf
        # A graph rerank only perturbs the top lexical candidate pool; this prevents
        # graph expansion from flooding the context with weak tail documents.
        top_pool = set(sorted(lexical, key=lambda i: (-lexical[i], i))[:50])
        for i, s in direct.items():
            if i in top_pool:
                scores[i] += 0.00002 * s
        for w in qtokens:
            for di in relation_docs.get(w, ()):
                if di in top_pool:
                    scores[di] += 0.00002
        if expand:
            for i, s in direct.items():
                for j, w in doc_neighbors[i].items():
                    if j in top_pool:
                        scores[j] += 0.000005 * s * w
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        return ranked, scores

    def graph_rank_pruned(query):
        """Hybrid rank boosted by deduplicated and hub-pruned SVO graph evidence."""
        _, base_scores = hybrid(query)
        qtokens = set(tok(query))
        qents = (
            set().union(*(compact_entity_token_index[w] for w in qtokens))
            if qtokens
            else set()
        )
        scores = collections.defaultdict(float, base_scores)
        direct = collections.Counter()
        for e in qents:
            idf = 1 / math.log(2 + len(compact_entity_docs[e]))
            for di in compact_entity_docs[e]:
                direct[di] += idf
        top_pool = set(sorted(base_scores, key=lambda i: (-base_scores[i], i))[:50])
        for di, value in direct.items():
            if di in top_pool:
                scores[di] += 0.00002 * value
        for word in qtokens:
            for di in compact_relation_docs.get(word, ()):
                if di in top_pool:
                    scores[di] += 0.00002
        return sorted(scores, key=lambda i: (-scores[i], i)), scores

    def hybrid(query):
        q = tok(query)
        sparse = collections.defaultdict(float)
        dense = collections.defaultdict(float)
        k1 = 1.5
        b = 0.75
        for w in set(q):
            idf = math.log(1 + (N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
            for i, tf in postings.get(w, []):
                sparse[i] += (
                    idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(terms[i]) / avg))
                )
            qweight = math.log(1 + (N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
            for i, value in tfidf_postings.get(w, []):
                dense[i] += qweight * value
        # Rank fusion avoids incompatible raw scales; TF-IDF adds lexical similarity.
        sr = sorted(sparse, key=lambda i: (-sparse[i], i))
        dr = sorted(dense, key=lambda i: (-dense[i], i))
        fused = collections.defaultdict(float)
        for rank, i in enumerate(sr):
            fused[i] += 0.5 / (60 + rank + 1)
        for rank, i in enumerate(dr):
            fused[i] += 0.5 / (60 + rank + 1)
        return sorted(fused, key=lambda i: (-fused[i], i)), fused

    def evaluate(retriever, name):
        rows = []
        for q in qs:
            raw = retriever(q["query"])
            if isinstance(raw, tuple):
                ranked, scoremap = raw
            else:
                ranked = raw
                # BM25 score map is reproducibly computed for abstention analysis.
                _, scoremap = bm25(q["query"], True)
            gold = {
                ids[e["title"]] for e in q["evidence_list"] if e.get("title") in ids
            }
            k = 10
            at_k = {}
            for kk in (1, 3, 5, 10):
                hitk = next(
                    (r + 1 for r, i in enumerate(ranked[:kk]) if i in gold), None
                )
                at_k[str(kk)] = {
                    "recall": len(set(ranked[:kk]) & gold) / len(gold) if gold else 0,
                    "mrr": 1 / hitk if hitk else 0,
                    "hit": int(hitk is not None),
                    "tokens": sum(context_token_counts[i] for i in ranked[:kk]),
                }
            hit = next((r + 1 for r, i in enumerate(ranked[:5]) if i in gold), None)
            rec = at_k["5"]["recall"]
            full_tokens = sum(context_token_counts[i] for i in ranked[:k])
            packed = {}
            retention = {}
            query_terms = set(tok(q["query"]))
            evidence = {
                ids[e["title"]]: tok(e.get("fact", ""))
                for e in q["evidence_list"]
                if e.get("title") in ids and e.get("fact")
            }
            retrieved_context = set(ranked[:k])
            full_fact_retention = []
            for evidence_doc, fact_terms in evidence.items():
                context_terms = (
                    set(terms[evidence_doc])
                    if evidence_doc in retrieved_context
                    else set()
                )
                full_fact_retention.append(
                    len(set(fact_terms) & context_terms) / len(set(fact_terms))
                    if fact_terms
                    else 0
                )
            full_fact_retention = (
                sum(full_fact_retention) / len(full_fact_retention)
                if full_fact_retention
                else None
            )
            for cap in (128, 256, 512):
                candidates = []
                for rank, di in enumerate(ranked[:k]):
                    for sent, st, st_tokens in sentence_cache[di]:
                        overlap = len(query_terms & set(st))
                        score = (overlap + 0.01) / (len(st) ** 0.5)
                        candidates.append((score, rank, sent, st, di, st_tokens))
                candidates.sort(key=lambda x: (-x[0], x[1]))
                used = 0
                chosen = collections.defaultdict(list)
                selected = []
                for _score, _rank, _sent, st, di, st_tokens in candidates:
                    remaining = cap - used
                    if remaining <= 0:
                        break
                    if st_tokens <= remaining:
                        selected.extend(st)
                        chosen[di].extend(st)
                        used += st_tokens
                packed[str(cap)] = used
                per_fact = []
                for di, fact_terms in evidence.items():
                    ft = set(fact_terms)
                    per_fact.append(len(ft & set(chosen[di])) / len(ft) if ft else 0)
                retention[str(cap)] = (
                    sum(per_fact) / len(per_fact) if per_fact else None
                )
            rows.append(
                {
                    "system": name,
                    "type": q["question_type"],
                    "recall_at_5": rec,
                    "rr_at_5": 1 / hit if hit else 0,
                    "hit_at_5": int(hit is not None),
                    "at_k": at_k,
                    "false_positive": int(not gold and bool(ranked[:k])),
                    "top_score": max(scoremap.values(), default=0),
                    "tokens": full_tokens,
                    "full_context_evidence_fact_token_recall": full_fact_retention,
                    "packed_context_tokens": packed,
                    "evidence_fact_token_recall": retention,
                    "retrieved": ranked[:k],
                    "gold": sorted(gold),
                }
            )
        return rows

    results = (
        evaluate(bm25, "BM25")
        + evaluate(hybrid, "Hybrid_BM25_TFIDF")
        + evaluate(lambda q: graph_rank(q, False), "GraphRAG_no_expansion")
        + evaluate(graph_rank, "GraphRAG_1hop")
        + evaluate(graph_rank_pruned, "GraphRAG_pruned")
    )
    (ROOT / "results/per_query.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in results)
    )
    summary = {}
    for system in [
        "BM25",
        "Hybrid_BM25_TFIDF",
        "GraphRAG_no_expansion",
        "GraphRAG_1hop",
        "GraphRAG_pruned",
    ]:
        allrows = [x for x in results if x["system"] == system]
        rr = [x for x in allrows if x["type"] != "null_query"]
        null = [x for x in allrows if x["type"] == "null_query"]
        summary[system] = {
            "recall@5": sum(x["recall_at_5"] for x in rr) / len(rr),
            "mrr@5": sum(x["rr_at_5"] for x in rr) / len(rr),
            "hit@5": sum(x["hit_at_5"] for x in rr) / len(rr),
            "mean_context_tokens": sum(x["tokens"] for x in rr) / len(rr),
            "mean_full_context_evidence_fact_token_recall": sum(
                x["full_context_evidence_fact_token_recall"] or 0 for x in rr
            )
            / len(rr),
            "packed_context_mean_tokens": {
                cap: sum(x["packed_context_tokens"][cap] for x in rr) / len(rr)
                for cap in ("128", "256", "512")
            },
            "mean_evidence_fact_token_recall": {
                cap: sum(x["evidence_fact_token_recall"][cap] or 0 for x in rr)
                / len(rr)
                for cap in ("128", "256", "512")
            },
            "null_false_positive_rate": sum(x["false_positive"] for x in null)
            / len(null),
            "by_type": {},
        }
        for typ in sorted(set(x["type"] for x in rr)):
            sub = [x for x in rr if x["type"] == typ]
            summary[system]["by_type"][typ] = {
                "n": len(sub),
                "recall@5": sum(x["recall_at_5"] for x in sub) / len(sub),
                "mrr@5": sum(x["rr_at_5"] for x in sub) / len(sub),
                "hit@5": sum(x["hit_at_5"] for x in sub) / len(sub),
            }
        thresholds = sorted({x["top_score"] for x in allrows})
        summary[system]["abstention_curve"] = [
            {
                "threshold": t,
                "answerable_recall": sum(x["top_score"] >= t for x in rr) / len(rr),
                "null_fpr": sum(x["top_score"] >= t for x in null) / len(null),
            }
            for t in (
                thresholds[:: max(1, len(thresholds) // 30)] if thresholds else []
            )
        ]
        summary[system]["by_k"] = {
            kk: {
                "recall": sum(x["at_k"][kk]["recall"] for x in rr) / len(rr),
                "mrr": sum(x["at_k"][kk]["mrr"] for x in rr) / len(rr),
                "hit": sum(x["at_k"][kk]["hit"] for x in rr) / len(rr),
                "mean_context_tokens": sum(x["at_k"][kk]["tokens"] for x in rr)
                / len(rr),
            }
            for kk in ("1", "3", "5", "10")
        }
    summary["dataset"] = {
        "documents": len(docs),
        "queries": len(qs),
        "sha256_corpus": hashlib.sha256(
            (ROOT / "data/corpus.json").read_bytes()
        ).hexdigest(),
        "sha256_queries": hashlib.sha256(
            (ROOT / "data/MultiHopRAG.json").read_bytes()
        ).hexdigest(),
        "k": 5,
        "token_estimator": (
            "cl100k_base over retrieved title+body; query and system-prompt "
            "tokens excluded"
        ),
    }
    (ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9, 6))
    series = [
        ("BM25", "#2878b5"),
        ("Hybrid BM25+TF-IDF", "#2ca02c"),
        ("GraphRAG relation rerank", "#e6ab02"),
        ("GraphRAG 1-hop", "#d95f02"),
        ("GraphRAG pruned", "#7b61a8"),
    ]
    system_keys = [
        "BM25",
        "Hybrid_BM25_TFIDF",
        "GraphRAG_no_expansion",
        "GraphRAG_1hop",
        "GraphRAG_pruned",
    ]
    markers = [("1", "o"), ("3", "s"), ("5", "^"), ("10", "D")]
    for (label, color), system in zip(series, system_keys, strict=True):
        points = [summary[system]["by_k"][kk] for kk, _ in markers]
        ax.plot(
            [p["mean_context_tokens"] for p in points],
            [p["recall"] for p in points],
            color=color,
            alpha=0.35,
            linewidth=1.4,
            zorder=1,
        )
        for (kk, marker), point in zip(markers, points, strict=True):
            ax.scatter(
                point["mean_context_tokens"],
                point["recall"],
                s=68,
                marker=marker,
                label=label if kk == "1" else None,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                zorder=2,
            )
    ax.set(
        xlabel="Mean retrieved context (cl100k tokens/query)",
        ylabel="Evidence Recall@k",
        title="Retrieval quality, token cost, and Pareto frontier",
        ylim=(0, 1),
    )
    ax.grid(alpha=0.22)
    system_legend = ax.legend(
        loc="lower right", fontsize=8, title="Retriever", frameon=True
    )
    ax.add_artist(system_legend)
    marker_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="0.35",
            linestyle="None",
            markersize=7,
            label=f"k={kk}",
        )
        for kk, marker in markers
    ]
    marker_legend = ax.legend(
        handles=marker_handles,
        loc="lower center",
        ncol=4,
        fontsize=8,
        title="Top-k",
        frameon=True,
        bbox_to_anchor=(0.43, 0.02),
    )
    ax.add_artist(marker_legend)
    all_points = sorted(
        (p["mean_context_tokens"], p["recall"])
        for system in system_keys
        for p in summary[system]["by_k"].values()
    )
    frontier = []
    best_recall = -1
    for token_cost, recall in all_points:
        if recall > best_recall:
            frontier.append((token_cost, recall))
            best_recall = recall
    if frontier:
        ax.plot(
            [point[0] for point in frontier],
            [point[1] for point in frontier],
            color="#222222",
            linestyle="--",
            linewidth=1.5,
            zorder=0,
        )
        frontier_handle = Line2D(
            [0],
            [0],
            color="#222222",
            linestyle="--",
            linewidth=1.5,
            label="Pareto frontier",
        )
        ax.legend(handles=[frontier_handle], loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/retrieval_tradeoff.png", dpi=180)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
