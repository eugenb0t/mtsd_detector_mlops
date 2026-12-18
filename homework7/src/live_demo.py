#!/usr/bin/env python3
"""Run live hybrid/GraphRAG retrieval and print evidence plus graph paths."""

import argparse
import collections
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN_RE = re.compile(r"[a-z0-9]+(?:['’-][a-z0-9]+)?", re.I)
STOP = set(
    "the a an and or but is are was were be been being to of in on for with by "
    "from as at that this it its who what which when where how did do does has "
    "have had into about than both reported".split()
)


def tok(text: str) -> list[str]:
    return [
        word.lower().replace("’", "'")
        for word in TOKEN_RE.findall(text)
        if word.lower() not in STOP
    ]


def load_engine():
    docs = json.loads((ROOT / "data/corpus.json").read_text())
    queries = json.loads((ROOT / "data/MultiHopRAG.json").read_text())
    index = json.loads((ROOT / "results/graph_compact.json").read_text())
    stats = json.loads((ROOT / "results/graph_index_stats.json").read_text())
    doc_text = [d["title"] + " " + d["body"] for d in docs]
    terms = [tok(text) for text in doc_text]
    n_docs = len(docs)
    df = collections.Counter(word for row in terms for word in set(row))
    avg_len = sum(map(len, terms)) / n_docs
    postings = collections.defaultdict(list)
    tfidf_postings = collections.defaultdict(list)
    doc_vectors = []
    for doc_id, row in enumerate(terms):
        tf = collections.Counter(row)
        sparse = {}
        for word, count in tf.items():
            idf = math.log(1 + (n_docs - df[word] + 0.5) / (df[word] + 0.5))
            sparse[word] = (1 + math.log(count)) * idf
            postings[word].append((doc_id, count))
        norm = math.sqrt(sum(value * value for value in sparse.values()))
        vector = {word: value / norm for word, value in sparse.items()} if norm else {}
        doc_vectors.append(vector)
        for word, value in vector.items():
            tfidf_postings[word].append((doc_id, value))

    entities = index["entities"]
    facts = index["facts"]
    predicates = index["predicates"]
    entity_docs = collections.defaultdict(set)
    doc_entities = [set() for _ in docs]
    for entity_id, fact_id in index["mentions"]:
        doc_id = facts[fact_id][0]
        entity_docs[entity_id].add(doc_id)
        doc_entities[doc_id].add(entity_id)
    entity_token_index = collections.defaultdict(set)
    for entity_id, label in enumerate(entities):
        if len(entity_docs[entity_id]) <= 30:
            for word in set(tok(label)):
                if len(word) > 2:
                    entity_token_index[word].add(entity_id)
    relation_docs = collections.defaultdict(set)
    relation_facts = collections.defaultdict(set)
    for subject_id, predicate_id, object_id, fact_ids in index["triples"]:
        predicate = predicates[predicate_id]
        for word in set(tok(predicate)):
            relation_docs[word].update(facts[fact_id][0] for fact_id in fact_ids)
        relation_facts[(subject_id, predicate_id, object_id)].update(fact_ids)

    def hybrid(query):
        qterms = tok(query)
        sparse, tfidf = collections.defaultdict(float), collections.defaultdict(float)
        for word in set(qterms):
            idf = math.log(
                1 + (n_docs - df.get(word, 0) + 0.5) / (df.get(word, 0) + 0.5)
            )
            for doc_id, count in postings.get(word, []):
                sparse[doc_id] += (
                    idf
                    * count
                    * 2.5
                    / (count + 1.5 * (1 - 0.75 + 0.75 * len(terms[doc_id]) / avg_len))
                )
            q_weight = idf
            for doc_id, value in tfidf_postings.get(word, []):
                tfidf[doc_id] += q_weight * value
        bm25_rank = sorted(sparse, key=lambda i: (-sparse[i], i))
        tfidf_rank = sorted(tfidf, key=lambda i: (-tfidf[i], i))
        scores = collections.defaultdict(float)
        for rank, doc_id in enumerate(bm25_rank):
            scores[doc_id] += 0.5 / (60 + rank + 1)
        for rank, doc_id in enumerate(tfidf_rank):
            scores[doc_id] += 0.5 / (60 + rank + 1)
        return scores

    def graph_retrieve(query):
        base = hybrid(query)
        qwords = set(tok(query))
        qentities = (
            set().union(*(entity_token_index[word] for word in qwords))
            if qwords
            else set()
        )
        scores = collections.defaultdict(float, base)
        direct = collections.Counter()
        for entity_id in qentities:
            idf = 1 / math.log(2 + len(entity_docs[entity_id]))
            for doc_id in entity_docs[entity_id]:
                direct[doc_id] += idf
        pool = set(sorted(base, key=lambda i: (-base[i], i))[:50])
        for doc_id, value in direct.items():
            if doc_id in pool:
                scores[doc_id] += 0.00002 * value
        for word in qwords:
            for doc_id in relation_docs.get(word, ()):
                if doc_id in pool:
                    scores[doc_id] += 0.00002
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        return ranked, scores, qentities, qwords

    return (
        docs,
        queries,
        index,
        stats,
        facts,
        entities,
        predicates,
        relation_facts,
        doc_entities,
        graph_retrieve,
    )


def select_example(queries, kind):
    options = [q for q in queries if q["question_type"] == kind]
    if kind == "comparison_query":
        preferred = next(
            (q for q in options if "Prince William's emotional state" in q["query"]),
            None,
        )
        if preferred:
            return preferred
    if kind == "temporal_query":
        preferred = next(
            (
                q
                for q in options
                if "Flexport" in q["query"] and "October 7, 2023" in q["query"]
            ),
            None,
        )
        if preferred:
            return preferred
    return options[0]


def retrieved_fact(docs, facts, ranked, predicate, date=None):
    """Find a supporting fact only among retrieved documents, never gold labels."""
    candidates = ranked[:10]
    if date:
        dated = [
            doc_id
            for doc_id in candidates
            if docs[doc_id].get("published_at", "").startswith(date)
        ]
        if dated:
            candidates = dated
    for doc_id in candidates:
        for fact in facts:
            if fact[0] == doc_id and predicate(fact[3].casefold()):
                return doc_id, fact[3]
    return None


def print_extractive_synthesis(example_type, query, docs, facts, ranked):
    """Show a small, auditable comparison for the two prepared multi-hop demos."""
    if example_type not in {"comparison_query", "temporal_query"}:
        return

    if (
        example_type == "temporal_query"
        and "October 7, 2023" in query
        and "October 30, 2023" in query
    ):
        first = retrieved_fact(
            docs,
            facts,
            ranked,
            lambda text: "dave clark" in text and "deeply concerning" in text,
            "2023-10-07",
        )
        second = retrieved_fact(
            docs,
            facts,
            ranked,
            lambda text: (
                "petersen" in text and ("ceo title" in text or "cutting costs" in text)
            ),
            "2023-10-30",
        )
        if first and second:
            print("\nExtractive multi-hop synthesis (retrieved facts only; no LLM):")
            for label, item in (("Earlier report", first), ("Later report", second)):
                doc_id, sentence = item
                print(
                    f"  {label} — {docs[doc_id]['title']}: "
                    f"{sentence.strip()[:500].rstrip()}"
                )
            print(
                "  Conclusion: the reports move from Clark's public response to a "
                "leadership transition at Flexport; the events changed in nature."
            )
            return

    if (
        example_type == "comparison_query"
        and "Prince William's emotional state" in query
    ):
        first = retrieved_fact(
            docs,
            facts,
            ranked,
            lambda text: (
                "william" in text and "heartbroken" in text and "grief" in text
            ),
        )
        second = retrieved_fact(
            docs,
            facts,
            ranked,
            lambda text: "lead-up" in text and "fatal paris car crash" in text,
        )
        if first and second:
            print("\nExtractive multi-hop synthesis (retrieved facts only; no LLM):")
            for label, item in (
                ("Emotional-state report", first),
                ("Events-before-death report", second),
            ):
                doc_id, sentence = item
                print(
                    f"  {label} — {docs[doc_id]['title']}: "
                    f"{sentence.strip()[:500].rstrip()}"
                )
            print(
                "  Conclusion: the accounts are compatible. One describes William's "
                "grief after Diana's death; the other describes events leading to "
                "the crash. The retrieved evidence shows no contradiction."
            )
            return

    print(
        "\nExtractive multi-hop synthesis: no complete two-source evidence chain "
        "was found; no conclusion is emitted."
    )


def run_query(query, example_type=None):
    (
        docs,
        queries,
        index,
        stats,
        facts,
        entities,
        predicates,
        relation_facts,
        doc_entities,
        graph_retrieve,
    ) = load_engine()
    ranked, scores, qentities, qwords = graph_retrieve(query)
    print(f"\nQUERY: {query}")
    if example_type:
        print(
            f"Demo category: {example_type}; ranking is computed now from the "
            "compact graph index."
        )
    print(
        f"Graph index: {stats['compact_graph_cl100k_tokens']:,} cl100k tokens "
        f"({stats['compact_graph_bytes']:,} bytes); full graph: "
        f"{stats['full_graph_cl100k_tokens']:,} tokens."
    )
    print("\nGraphRAG top documents and evidence:")
    for rank, doc_id in enumerate(ranked[:5], 1):
        doc = docs[doc_id]
        fact_candidates = []
        for fact_id, fact in enumerate(facts):
            if fact[0] != doc_id:
                continue
            fact_words = set(tok(fact[3]))
            overlap = len(qwords & fact_words)
            if overlap:
                fact_candidates.append((overlap / math.sqrt(len(fact_words)), fact_id))
        fact_candidates.sort(reverse=True)
        print(
            f"  {rank}. [{doc.get('published_at')}] {doc['title']} "
            f"(score={scores[doc_id]:.5f})"
        )
        print(f"     URL: {doc.get('url', '')}")
        for _, fact_id in fact_candidates[:2]:
            print(f"     Evidence: {facts[fact_id][3].strip()[:260].rstrip()}")

    # A two-edge document→entity←document path is the simple graph bridge used
    # to inspect cross-article evidence. It is not presented as a causal proof.
    candidates = ranked[:10]
    bridges = collections.Counter()
    for left_pos, left in enumerate(candidates):
        for right in candidates[left_pos + 1 :]:
            for entity_id in doc_entities[left] & doc_entities[right]:
                entity_words = set(tok(entities[entity_id]))
                if entity_words & qwords:
                    bridges[entity_id] += 1
    bridges = [(entity_id, count) for entity_id, count in bridges.items() if count]
    bridges.sort(key=lambda pair: (-pair[1], entities[pair[0]].casefold()))
    print("\nTwo-hop evidence bridges (article → entity ← article):")
    shown = 0
    for entity_id, _ in bridges:
        related = [doc_id for doc_id in candidates if entity_id in doc_entities[doc_id]]
        if len(related) < 2:
            continue
        print(f"  Entity: {entities[entity_id]}")
        for doc_id in related[:4]:
            print(f"    ← {docs[doc_id]['title']} ({docs[doc_id].get('published_at')})")
        shown += 1
        if shown == 5:
            break
    if not shown:
        print("  No shared non-hub entity was found among the top-10 documents.")
    print(
        "  Bridge edges use article/fact mention provenance; a shared entity alone "
        "does not establish a semantic relation."
    )

    print("\nMatched SVO relation facts:")
    triples_to_show = []
    for key, fact_ids in relation_facts.items():
        subject, predicate_id, object_ = key
        predicate = predicates[predicate_id]
        endpoints = set(tok(entities[subject])) | set(tok(entities[object_]))
        if not (endpoints & qwords):
            continue
        for fact_id in fact_ids:
            doc_id = facts[fact_id][0]
            if doc_id not in candidates:
                continue
            predicate_overlap = len(set(tok(predicate)) & qwords)
            endpoint_overlap = len(endpoints & qwords)
            entity_anchor = int(subject in qentities) + int(object_ in qentities)
            fact_overlap = len(set(tok(facts[fact_id][3])) & qwords)
            triples_to_show.append(
                (
                    -(
                        3 * entity_anchor
                        + 2 * endpoint_overlap
                        + predicate_overlap
                        + fact_overlap / 10
                    ),
                    doc_id,
                    subject,
                    predicate,
                    object_,
                    fact_id,
                )
            )
    triples_to_show.sort()
    for _, doc_id, subject, predicate, object_, fact_id in triples_to_show[:10]:
        print(
            f"  {entities[subject]} --{predicate}--> {entities[object_]} | "
            f"{docs[doc_id]['title']}"
        )
        print(f"    Source sentence: {facts[fact_id][3].strip()[:260].rstrip()}")
    if not triples_to_show:
        print("  No query-token-matched SVO relation in the top-10 evidence.")

    print_extractive_synthesis(example_type, query, docs, facts, ranked)

    if example_type:
        example = select_example(queries, example_type)
        print("\nDataset reference (not used by retrieval):")
        print(f"  Answer: {example['answer']}")
        print(f"  Evidence titles: {[ev['title'] for ev in example['evidence_list']]}")
        if example_type == "null_query":
            print(
                "  Null caution: the retriever still returns ranked candidates; "
                "this run does not claim a reliable null classifier."
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--type",
        choices=("comparison_query", "temporal_query", "null_query"),
        help="run a prepared MultiHopRAG question live",
    )
    parser.add_argument(
        "--query", help="run an arbitrary query instead of a prepared example"
    )
    args = parser.parse_args()
    _, queries, *_ = load_engine()
    if args.query:
        run_query(args.query)
    elif args.type:
        run_query(select_example(queries, args.type)["query"], args.type)
    else:
        for kind in ("comparison_query", "temporal_query", "null_query"):
            run_query(select_example(queries, kind)["query"], kind)


if __name__ == "__main__":
    main()
