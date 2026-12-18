import json
import unittest
from src.extraction import (
    normalize_text, object_in_passage, triple_key, parse_triples,
    filter_triples, collect_triples, extraction_statistics,
)


class ExtractionTests(unittest.TestCase):
    def test_unicode_and_punctuation(self):
        self.assertEqual(normalize_text("  ＡÉ—John's  "), "aé john s")

    def test_whole_token_grounding(self):
        self.assertTrue(object_in_passage("John Carpenter", "Directed by JOHN Carpenter."))
        self.assertFalse(object_in_passage("John", "Johnson directed it"))
        self.assertFalse(object_in_passage("Austria", "Austrian movie"))
        self.assertFalse(object_in_passage("!!!", "any text"))

    def test_malformed_json(self):
        for raw in ("broken", '{"subject":"A"}', "null", "["):
            self.assertEqual(parse_triples(raw, "p1"), ([], 0, True))

    def test_empty_array_valid(self):
        self.assertEqual(parse_triples("[]", "p1"), ([], 0, False))

    def test_fenced_json(self):
        raw = '<think>debug</think>\n```json\n[{"subject":"A","relation":"r","object":"B"}]\n```'
        triples, invalid, malformed = parse_triples(raw, "p1")
        self.assertEqual(triples, [{"subject":"A","relation":"r","object":"B","source_doc_id":"p1"}])
        self.assertEqual((invalid, malformed), (0, False))

    def test_invalid_items_and_source_provenance(self):
        raw = json.dumps([None, {"subject":"A","relation":"r","object":" "},
                          {"subject":"A","relation":12,"object":"B"},
                          {"subject":" A ","relation":"r","object":"B","source_doc_id":"fake"}])
        triples, invalid, malformed = parse_triples(raw, "p1")
        self.assertEqual((invalid, malformed), (3, False))
        self.assertEqual(triples[0]["source_doc_id"], "p1")
        self.assertEqual(triples[0]["subject"], "A")

    def test_filter_and_dedup_by_source(self):
        base = {"subject":"A","relation":"r","object":"B"}
        a = {**base,"source_doc_id":"p1"}
        duplicate = {**a,"subject":"a"}
        other = {**base,"source_doc_id":"p2"}
        missing = {**a,"object":"C"}
        accepted,rejected = filter_triples([a,duplicate,missing],"B")
        self.assertEqual(rejected,[missing])
        log=[{"valid":[a,duplicate,missing],"accepted":accepted,"rejected":rejected,
              "invalid_json":False,"invalid_items":0},
             {"valid":[other],"accepted":[other],"rejected":[],
              "invalid_json":False,"invalid_items":0}]
        b,af,r,d=collect_triples(log)
        self.assertEqual([len(b),len(af),len(r),len(d)], [4,3,1,2])
        self.assertEqual(triple_key(a),triple_key(duplicate))
        stats=extraction_statistics(log,b,af,r,d)
        self.assertEqual(stats["filter_retention_pct"],75)
        self.assertEqual(stats["unique_accepted_triples"],2)
