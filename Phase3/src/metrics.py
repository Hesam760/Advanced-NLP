from collections import defaultdict
from .extraction import normalize_text, triple_key
from .knowledge_graph import entity_name

def pct(n, d):
    return 100 * n / d if d else None

def extraction_recall(triples, scope, source_aware=False):
    keys = defaultdict(set)
    pairs = defaultdict(set)
    for t in triples:
        s, r, o = triple_key(t)
        keys[(s, r, o)].add(t["source_doc_id"])
        pairs[(s, o)].add(t["source_doc_id"])

    strict, pair = 0, 0
    for s, r, o in scope:
        sources = scope[(s, r, o)] if source_aware else None
        strict += bool(keys[(s, r, o)] & sources if source_aware else keys[(s, r, o)])
        pair += bool(pairs[(s, o)] & sources if source_aware else pairs[(s, o)])
    return {
        "Gold triples": len(scope),
        "Strict Recall (%)": pct(strict, len(scope)),
        "Entity-Pair Recall (%)": pct(pair, len(scope)),
    }

def gold_evidence_scopes(labels, docs, subset_ids):
    gold_occurrences = [tuple(normalize_text(x) for x in t)
                        for row in labels for t in row["evidence_triples"]]
    gold_triples = set(gold_occurrences)
    gold_docs = {d for row in labels for d in row["gold_doc_ids"]}
    subset = set(subset_ids)
    mapped = defaultdict(set)
    unmapped = 0

    for row in labels:
        for s, r, o in row["evidence_triples"]:
            key = tuple(normalize_text(x) for x in (s, r, o))
            sources = {d for d in row["gold_doc_ids"]
                       if entity_name(docs[d]["title"]) == entity_name(s)}
            if sources:
                mapped[key].update(sources)
            else:
                unmapped += 1

    subset_gold = {key: ids & subset for key, ids in mapped.items() if ids & subset}
    return gold_occurrences, gold_triples, gold_docs, subset_gold, unmapped


def evaluate_extraction(before, extracted, labels, docs, subset_ids):
    gold_occurrences, gold_triples, gold_docs, subset_gold, unmapped = gold_evidence_scopes(labels, docs, subset_ids)
    subset = set(subset_ids)
    recall_rows = []
    for stage, triples in [("Before filter", before), ("After filter", extracted)]:
        for name, scope, aware in [
            ("All Dev (unique)", gold_triples, False),
            ("All Dev (occurrences)", gold_occurrences, False),
            ("Mapped subset", subset_gold, True),
        ]:
            recall_rows.append({"Stage": stage, "Scope": name,
                                **extraction_recall(triples, scope, aware)})

    coverage = []
    for stage, triples in [("Before", before), ("After", extracted)]:
        sources = {t["source_doc_id"] for t in triples}
        for name, gold in [("All Dev", gold_docs), ("Subset Dev", gold_docs & subset)]:
            coverage.append({"Stage":stage, "Scope":name, "Gold documents":len(gold),
                             "Covered":len(sources & gold), "Coverage (%)":pct(len(sources & gold), len(gold))})
    counts = {"unmapped_evidence_occurrences": unmapped, "mapped_subset_gold_triples": len(subset_gold)}
    return recall_rows, coverage, counts
