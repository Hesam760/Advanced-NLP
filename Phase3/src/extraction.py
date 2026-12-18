import json
import re
import unicodedata

def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text, flags=re.UNICODE))

def object_in_passage(obj, text):
    obj = normalize_text(obj)
    return bool(obj) and f" {obj} " in f" {normalize_text(text)} "

def triple_key(triple):
    return tuple(normalize_text(triple[key])
                 for key in ("subject", "relation", "object"))

def parse_triples(raw, doc_id):
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.I).strip()
    try:
        items = json.loads(clean)
    except json.JSONDecodeError:
        return [], 0, True

    if not isinstance(items, list):
        return [], 0, True

    triples, invalid_items = [], 0
    keys = ("subject", "relation", "object")
    for item in items:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(k), str) and item[k].strip() for k in keys
        ):
            invalid_items += 1
            continue
        triple = {k: item[k].strip() for k in keys}
        triple["source_doc_id"] = doc_id
        triples.append(triple)
    return triples, invalid_items, False

def filter_triples(triples, text):
    accepted, rejected = [], []
    for t in triples:
        target = accepted if object_in_passage(t["object"], text) else rejected
        target.append(t)
    return accepted, rejected

def collect_triples(extraction_log):
    before = [t for row in extraction_log for t in row["valid"]]
    after = [t for row in extraction_log for t in row["accepted"]]
    removed = [t for row in extraction_log for t in row["rejected"]]
    unique = {(triple_key(t), t["source_doc_id"]): t for t in after}
    return before, after, removed, list(unique.values())


def extraction_statistics(extraction_log, before, after, removed, extracted):
    return {
        "passages": len(extraction_log),
        "invalid_json_responses": sum(r["invalid_json"] for r in extraction_log),
        "invalid_triple_items": sum(r["invalid_items"] for r in extraction_log),
        "responses_with_any_invalid_output": sum(
            r["invalid_json"] or r["invalid_items"] > 0 for r in extraction_log
        ),
        "valid_triples_before_filter": len(before),
        "triples_after_filter_before_dedup": len(after),
        "removed_by_filter": len(removed),
        "unique_accepted_triples": len(extracted),
        "filter_retention_pct": 100 * len(after) / len(before) if before else None,
    }
