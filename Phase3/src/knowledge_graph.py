import re
from collections import defaultdict, deque
from .extraction import normalize_text
from .phase2_core import rrf_fusion

def entity_name(text):
    stripped = re.sub(r"\([^)]*\)", " ", text)
    return normalize_text(stripped) or normalize_text(text)

class KnowledgeGraph:
    def __init__(self, triples, doc_ids, settings):
        self.triples = triples
        self.doc_ids = set(doc_ids)
        self.settings = settings
        self.stopwords = set(settings["stopwords"].split())
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)
        self.node_names = {}

        for i, t in enumerate(triples):
            assert t["source_doc_id"] in self.doc_ids
            assert all(isinstance(t[k], str) and t[k].strip()
                       for k in ("subject", "relation", "object"))
            s, o = entity_name(t["subject"]), entity_name(t["object"])
            if not s or not o:
                continue
            self.outgoing[s].append((i, o))
            self.incoming[o].append((i, s))
            self.node_names.setdefault(s, t["subject"])
            self.node_names.setdefault(o, t["object"])

        self.aliases = self.build_aliases()
        self.max_alias_words = max(map(len, self.aliases), default=0)

    def build_aliases(self):
        aliases = defaultdict(set)
        for t in self.triples:
            for field in ("subject", "object"):
                name = t[field]
                node = entity_name(name)
                for alias in {normalize_text(name), node}:
                    words = alias.split()
                    if words and not all(w.isdigit() or w in self.stopwords for w in words):
                        if len(words) > 1 or node in self.outgoing:
                            aliases[tuple(words)].add(node)
        return aliases

    def link_entities(self, question):
        words = normalize_text(question).split()
        matches = []
        for start in range(len(words)):
            for end in range(start + 1, min(len(words), start + self.max_alias_words) + 1):
                for node in sorted(self.aliases.get(tuple(words[start:end]), ())):
                    matches.append((start, end, node))

        matches.sort(key=lambda m: (-(m[1]-m[0]), m[2] not in self.outgoing, m[0], m[2]))
        occupied, chosen = set(), []
        for start, end, node in matches:
            span = set(range(start, end))
            if not span & occupied and node not in [m[2] for m in chosen]:
                chosen.append((start, end, node))
                occupied.update(span)
        return [node for _, _, node in sorted(chosen)][:self.settings["max_seeds"]]

    def traversal_edges(self, node, question_words):
        edges = self.outgoing.get(node) or self.incoming.get(node, [])

        def rank(item):
            edge_id, neighbor = item
            relation = set(normalize_text(self.triples[edge_id]["relation"]).split())
            relevance = len(relation & question_words)
            return (-relevance, neighbor not in self.outgoing, edge_id)

        return sorted(edges, key=rank)[:self.settings["max_neighbors"]]

    def bfs(self, question, seeds, depth):
        queue = deque((node, 0) for node in seeds)
        visited = set(seeds)
        used_edges, result = set(), []
        words = set(normalize_text(question).split()) - self.stopwords
        max_edges = self.settings["max_edges"]

        while queue and len(result) < max_edges:
            node, distance = queue.popleft()
            if distance >= depth:
                continue
            for edge_id, neighbor in self.traversal_edges(node, words):
                if edge_id not in used_edges:
                    result.append({**self.triples[edge_id], "hop": distance + 1,
                                   "from_node": node, "to_node": neighbor})
                    used_edges.add(edge_id)
                if len(result) >= max_edges:
                    break
                degree = len(self.outgoing.get(neighbor, [])) + len(self.incoming.get(neighbor, []))
                if (neighbor not in visited and neighbor in self.outgoing
                        and degree <= self.settings["max_node_degree"]):
                    visited.add(neighbor)
                    queue.append((neighbor, distance + 1))
        return result

    def graph_rank(self, question, depth):
        seeds = self.link_entities(question)
        edges = self.bfs(question, seeds, depth)
        ranked = list(dict.fromkeys(t["source_doc_id"] for t in edges))
        return seeds, edges, ranked

    def retrieve(self, question, hybrid, depth, fuse, top_k, rank_constant):
        seeds, edges, ranked = self.graph_rank(question["question"], depth)
        if fuse:
            retrieved = rrf_fusion([ranked[:top_k], hybrid], k=top_k,
                                   rank_constant=rank_constant)
            assert len(retrieved) == top_k
        else:
            retrieved = ranked[:top_k]

        assert len(retrieved) == len(set(retrieved))
        assert set(retrieved) <= self.doc_ids
        return {
            "qid": question["qid"],
            "linked_entities": [self.node_names[n] for n in seeds],
            "edges": edges, "graph_ranked": ranked, "hybrid_ranked": hybrid,
            "retrieved": retrieved,
        }
