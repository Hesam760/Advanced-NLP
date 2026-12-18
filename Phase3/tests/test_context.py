import unittest
from src.context import pack_graph_context, token_count, answer_question


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

class ContextTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer=WordTokenizer()
        self.docs={"p1":{"doc_id":"p1","title":"Film","text":"Directed by Celina Murga."},
                   "p2":{"doc_id":"p2","title":"Long","text":"word "*100}}
        self.gen={"max_context_tokens":35,"graph_token_reserve":12,
                  "graph_header":"Graph relations:","prompt_text":"Only evidence",
                  "max_new_tokens":160}
        self.retrieval={"retrieved":["p1","p2"],"edges":[
            {"subject":"Film","relation":"director","object":"Celina Murga","source_doc_id":"p1"},
            {"subject":"Long","relation":"r","object":"X","source_doc_id":"p2"}]}
        self.q={"qid":"q1","question":"Who?"}

    def test_combined_budget_and_provenance(self):
        context,packed,facts=pack_graph_context(self.retrieval,self.tokenizer,self.docs,self.gen)
        self.assertLessEqual(token_count(context,self.tokenizer),35)
        self.assertEqual(packed,["p1"])
        self.assertEqual(facts,["Film — director — Celina Murga [p1]"])
        self.assertNotIn("[p2]",context)

    def test_zero_graph_budget(self):
        gen={**self.gen,"graph_token_reserve":0}
        _,packed,facts=pack_graph_context(self.retrieval,self.tokenizer,self.docs,gen)
        self.assertEqual(packed,["p1"])
        self.assertEqual(facts,[])

    def test_empty_retrieval_abstains_without_model(self):
        def forbidden(*args):raise AssertionError("No model should run")
        result=answer_question(self.q,{"retrieved":[],"edges":[]},forbidden,self.tokenizer,self.docs,self.gen)
        self.assertTrue(result["prediction"]["abstained"])
        self.assertEqual(result["context_tokens"],0)

    def test_valid_citation(self):
        def generate(system,prompt,tokens):
            self.assertIn("QUESTION:",prompt)
            self.assertEqual(tokens,160)
            return '{"answer":"Celina Murga","cited":["p1"],"abstained":false}'
        result=answer_question(self.q,self.retrieval,generate,self.tokenizer,self.docs,self.gen)
        self.assertEqual(result["prediction"]["answer"],"Celina Murga")
        self.assertEqual(result["prediction"]["cited"],["p1"])

    def test_retrieved_but_not_packed_citation_rejected(self):
        result=answer_question(self.q,self.retrieval,
            lambda *args:'{"answer":"X","cited":["p2"],"abstained":false}',
            self.tokenizer,self.docs,self.gen)
        self.assertTrue(result["prediction"]["abstained"])
        self.assertEqual(result["prediction"]["cited"],[])
