#!/usr/bin/env python3
"""Build a provenance-preserving entity/fact graph with transparent regex IE."""

import hashlib
import json
import re
from pathlib import Path

import spacy

ROOT = Path(__file__).resolve().parents[1]
ENTITY = re.compile(
    r"\b[A-Z][a-zA-Z0-9&.'’\-]*(?:\s+(?:[A-Z][a-zA-Z0-9&.'’\-]*|of|the|and)){0,4}\b"
)
SENT = re.compile(r"(?<=[.!?])\s+")
DATE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,\s+\d{4})?|\b(?:19|20)\d{2}\b"
)


def main():
    docs = json.loads((ROOT / "data/corpus.json").read_text())
    nodes = []
    edges = []
    entids = {}
    nlp = spacy.load("en_core_web_sm")

    def entity_id(name):
        key = " ".join(name.lower().split()).strip(" .,'’")
        if key not in entids:
            entids[key] = f"e{len(entids)}"
            nodes.append({"id": entids[key], "type": "entity", "label": name.strip()})
        return entids[key]

    for di, d in enumerate(docs):
        body = d["body"]
        sentences = SENT.split(body)
        for si, s in enumerate(sentences):
            s = s.strip()
            if len(s) < 35:
                continue
            parsed = nlp(s)
            es = []
            mentions = []
            for match in ENTITY.finditer(s):
                e = match.group()
                e = e.strip(" .,'’")
                if len(e) > 2 and len(e.split()) <= 5:
                    eid = entity_id(e)
                    if eid not in es:
                        es.append(eid)
                        mentions.append((match.start(), match.end(), eid))
            dates = DATE.findall(s)
            if not es:
                continue
            fid = f"f{len(nodes)}"
            nodes.append(
                {
                    "id": fid,
                    "type": "fact",
                    "text": s,
                    "source_title": d["title"],
                    "source_url": d.get("url"),
                    "source_id": di,
                    "sentence_id": si,
                    "published_at": d.get("published_at"),
                    "dates": dates,
                }
            )
            for eid in es:
                edges.append({"source": eid, "target": fid, "relation": "mentioned_in"})
            chunks = list(parsed.noun_chunks)
            subjects = [t for t in parsed if t.dep_ in {"nsubj", "nsubjpass", "csubj"}]
            for verb in (t for t in parsed if t.pos_ == "VERB"):
                subject = next((t for t in subjects if t.head == verb), None)
                obj = next(
                    (
                        t
                        for t in verb.children
                        if t.dep_ in {"dobj", "obj", "attr", "oprd", "dative"}
                    ),
                    None,
                )
                if subject is None or obj is None:
                    continue
                subj_chunk = next((c for c in chunks if c.root == subject), None)
                obj_chunk = next((c for c in chunks if c.root == obj), None)
                subj_text = (subj_chunk.text if subj_chunk else subject.text).strip()
                obj_text = (obj_chunk.text if obj_chunk else obj.text).strip()
                if len(subj_text) > 100 or len(obj_text) > 100:
                    continue
                subj_id = entity_id(subj_text)
                obj_id = entity_id(obj_text)
                predicate = verb.lemma_.lower()
                if any(c.dep_ == "neg" for c in verb.children):
                    predicate = "not_" + predicate
                edges.append(
                    {
                        "source": subj_id,
                        "target": obj_id,
                        "relation": "semantic_triple",
                        "predicate": predicate,
                        "subject_text": subj_text,
                        "object_text": obj_text,
                        "evidence_fact": fid,
                        "source_id": di,
                        "sentence_id": si,
                        "confidence": "spacy_dependency",
                    }
                )
            # Surface predicate triples: consecutive entity mentions and the intervening
            # text are retained verbatim with the sentence fact as provenance.
            for left, right in zip(mentions, mentions[1:], strict=False):
                predicate = " ".join(s[left[1] : right[0]].split()).strip(" ,;:-")
                if predicate and len(predicate) <= 120:
                    edges.append(
                        {
                            "source": left[2],
                            "target": right[2],
                            "relation": "surface_predicate",
                            "predicate": predicate,
                            "evidence_fact": fid,
                            "source_id": di,
                            "sentence_id": si,
                        }
                    )
    # Aggregate entity co-occurrence relation edges with supporting fact provenance.
    co = {}
    fact_entities = {}
    for edge in edges:
        fact_entities.setdefault(edge["target"], []).append(edge["source"])
    for f, ents in fact_entities.items():
        for i, a in enumerate(ents):
            for b in ents[i + 1 :]:
                pair = tuple(sorted((a, b)))
                co.setdefault(pair, []).append(f)
    for (a, b), facts in co.items():
        edges.append(
            {"source": a, "target": b, "relation": "co_occurs", "evidence_facts": facts}
        )
    graph = {
        "schema": "entity-fact-svo-relations-v3",
        "extraction": (
            "regex entity spans plus spaCy en_core_web_sm dependency "
            "subject-verb-object triples with source provenance; surface "
            "predicate spans are retained as fallback"
        ),
        "nlp_model": "en_core_web_sm 3.8.0",
        "documents": len(docs),
        "entity_nodes": len(entids),
        "fact_nodes": sum(n["type"] == "fact" for n in nodes),
        "semantic_triple_edges": sum(e["relation"] == "semantic_triple" for e in edges),
        "edge_count": len(edges),
        "source_sha256": hashlib.sha256(
            (ROOT / "data/corpus.json").read_bytes()
        ).hexdigest(),
        "nodes": nodes,
        "edges": edges,
    }
    out = ROOT / "results/graph.json"
    out.write_text(json.dumps(graph, ensure_ascii=False, separators=(",", ":")))
    graph["indexing_stats"] = {
        "graph_json_bytes": out.stat().st_size,
        "fact_text_tokens_regex": sum(
            len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", n.get("text", "")))
            for n in nodes
            if n["type"] == "fact"
        ),
        "entity_label_tokens_regex": sum(
            len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", n.get("label", "")))
            for n in nodes
            if n["type"] == "entity"
        ),
        "token_estimator": "regex word tokens, not model tokenizer",
    }
    out.write_text(json.dumps(graph, ensure_ascii=False, separators=(",", ":")))
    graph["indexing_stats"]["serialized_graph_regex_tokens"] = 0
    graph["indexing_stats"]["serialized_graph_bytes"] = 0
    for _ in range(5):
        out.write_text(json.dumps(graph, ensure_ascii=False, separators=(",", ":")))
        serialized = out.read_text()
        graph["indexing_stats"]["serialized_graph_regex_tokens"] = len(
            re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", serialized)
        )
        graph["indexing_stats"]["serialized_graph_bytes"] = out.stat().st_size
    out.write_text(json.dumps(graph, ensure_ascii=False, separators=(",", ":")))
    print(
        {
            k: graph[k]
            for k in (
                "documents",
                "entity_nodes",
                "fact_nodes",
                "edge_count",
                "indexing_stats",
                "source_sha256",
            )
        }
    )


if __name__ == "__main__":
    main()
