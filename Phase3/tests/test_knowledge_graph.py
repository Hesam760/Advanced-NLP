import unittest
from src.knowledge_graph import KnowledgeGraph, entity_name
from src.phase2_core import rrf_fusion

SETTINGS = {
    "stopwords":"a the who what in born", "max_seeds":8,
    "max_neighbors":12, "max_edges":180, "max_node_degree":100,
}

def triple(s,r,o,d):
    return {"subject":s,"relation":r,"object":o,"source_doc_id":d}

class GraphTests(unittest.TestCase):
    def setUp(self):
        self.triples = [
            triple("River Film (2014)","director","Celina Murga","p1"),
            triple("Celina Murga","date of birth","1973","p2"),
            triple("Escape Film","director","John Carpenter","p3"),
            triple("John Carpenter","date of birth","1948","p4"),
        ]
        self.ids={f"p{i}" for i in range(1,13)}
        self.graph=KnowledgeGraph(self.triples,self.ids,SETTINGS)
        self.q={"qid":"q1","question":"Which director of River Film was born later than Escape Film?"}

    def test_normalization(self):
        self.assertEqual(entity_name("River Film (2014)"),"river film")
        self.assertEqual(entity_name("(Name)"),"name")

    def test_longest_entity_and_parenthetical_alias(self):
        g=KnowledgeGraph(self.triples+[triple("River","r","The","p5")],self.ids,SETTINGS)
        self.assertEqual(g.link_entities("River Film (2014)"),["river film"])
        self.assertEqual(g.link_entities("the 1973"),[])

    def test_two_hops_reaches_bridge_documents(self):
        seeds,e1,r1=self.graph.graph_rank(self.q["question"],1)
        _,e2,r2=self.graph.graph_rank(self.q["question"],2)
        self.assertEqual(seeds,["river film","escape film"])
        self.assertEqual(r1,["p1","p3"])
        self.assertEqual(r2,["p1","p3","p2","p4"])
        self.assertEqual([e["hop"] for e in e2],[1,1,2,2])
        self.assertEqual(e2[2]["from_node"],"celina murga")
        self.assertEqual(e2[2]["source_doc_id"],"p2")

    def test_sink_incoming_fallback(self):
        triples=[triple("A","r","Jane Doe","p1")]
        graph=KnowledgeGraph(triples,self.ids,SETTINGS)
        _,edges,ranked=graph.graph_rank("Jane Doe",1)
        self.assertEqual(ranked,["p1"])
        self.assertEqual(edges[0]["from_node"],"jane doe")
        self.assertEqual(edges[0]["to_node"],"a")

    def test_outgoing_preferred(self):
        _,_,ranked=self.graph.graph_rank("Celina Murga",1)
        self.assertEqual(ranked,["p2"])

    def test_neighbor_edge_and_degree_caps(self):
        g=KnowledgeGraph(self.triples,self.ids,{**SETTINGS,"max_edges":1})
        self.assertEqual(len(g.graph_rank(self.q["question"],2)[1]),1)
        g=KnowledgeGraph(self.triples,self.ids,{**SETTINGS,"max_node_degree":1})
        self.assertEqual(g.graph_rank(self.q["question"],2)[2],["p1","p3"])
        g=KnowledgeGraph([triple("River Film","r","A","p1"),
                          triple("River Film","r","B","p2")],self.ids,
                         {**SETTINGS,"max_neighbors":1})
        self.assertEqual(len(g.graph_rank("River Film",1)[1]),1)

    def test_cycle_no_repeat_edges(self):
        g=KnowledgeGraph([triple("Alpha","r","Beta","p1"),
                          triple("Beta","r","Alpha","p2")],self.ids,SETTINGS)
        self.assertEqual(len(g.graph_rank("Alpha",5)[1]),2)

    def test_graph_only_short_list(self):
        h=[f"p{i}" for i in range(3,13)]
        r=self.graph.retrieve(self.q,h,2,False,10,60)
        self.assertEqual(r["retrieved"],["p1","p3","p2","p4"])

    def test_fusion_and_fallback(self):
        hybrid=[f"p{i}" for i in range(3,13)]
        r=self.graph.retrieve(self.q,hybrid,2,True,10,60)
        self.assertEqual(r["retrieved"],rrf_fusion([["p1","p3","p2","p4"],hybrid],k=10,rank_constant=60))
        self.assertEqual(len(set(r["retrieved"])),10)
        unknown={"qid":"q2","question":"Unknown"}
        self.assertEqual(self.graph.retrieve(unknown,hybrid,2,True,10,60)["retrieved"],hybrid)
        self.assertEqual(self.graph.retrieve(unknown,hybrid,2,False,10,60)["retrieved"],[])

    def test_rrf_repeated_documents_and_tie(self):
        self.assertEqual(rrf_fusion([["b","a","a"],["a","b"]],k=3,rank_constant=60),["a","b"])

    def test_unknown_provenance_rejected(self):
        with self.assertRaises(AssertionError):
            KnowledgeGraph([triple("A","r","B","unknown")],self.ids,SETTINGS)
