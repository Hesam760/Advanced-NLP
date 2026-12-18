import unittest
from src.metrics import extraction_recall, gold_evidence_scopes, evaluate_extraction, pct


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.triples=[{"subject":"A","relation":"different","object":"B","source_doc_id":"p1"},
                      {"subject":"C","relation":"r","object":"D","source_doc_id":"p2"}]
        self.gold={("a","r","b"),("c","r","d")}

    def test_strict_vs_pair(self):
        result=extraction_recall(self.triples,self.gold)
        self.assertEqual(result["Strict Recall (%)"],50)
        self.assertEqual(result["Entity-Pair Recall (%)"],100)

    def test_ordered_pair(self):
        result=extraction_recall(self.triples,{("b","different","a")})
        self.assertEqual(result["Entity-Pair Recall (%)"],0)

    def test_source_aware_scope(self):
        scope={("a","different","b"):{"p2"}}
        result=extraction_recall(self.triples,scope,True)
        self.assertEqual(result["Strict Recall (%)"],0)
        self.assertEqual(result["Entity-Pair Recall (%)"],0)

    def test_gold_title_mapping_and_coverage(self):
        docs={"p1":{"title":"A (film)"},"p2":{"title":"C"}}
        labels=[{"evidence_triples":[["A","different","B"],["C","r","D"],["X","r","Y"]],
                 "gold_doc_ids":["p1","p2"]}]
        occ,unique,gold,subset,unmapped=gold_evidence_scopes(labels,docs,["p1"])
        self.assertEqual((len(occ),len(unique),len(gold),len(subset),unmapped),(3,3,2,1,1))
        recall,coverage,counts=evaluate_extraction(self.triples,self.triples[:1],labels,docs,["p1"])
        self.assertEqual(recall[5]["Strict Recall (%)"],100)
        self.assertEqual(coverage[2]["Coverage (%)"],50)
        self.assertEqual(coverage[3]["Coverage (%)"],100)
        self.assertEqual(counts["unmapped_evidence_occurrences"],1)

    def test_empty_scope(self):
        self.assertIsNone(pct(0,0))
        self.assertIsNone(extraction_recall([],set())["Strict Recall (%)"])
