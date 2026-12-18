from .phase2_core import passage_block, pack_context, parse_grounded_output

def token_count(text, tokenizer):
    return len(tokenizer.encode(text, add_special_tokens=False))

def verbalize(triple):
    return (f'{triple["subject"]} — {triple["relation"]} — {triple["object"]}'
            f' [{triple["source_doc_id"]}]')

def pack_graph_context(retrieval, tokenizer, docs, generation):
    context_budget = generation["max_context_tokens"]
    graph_budget = generation["graph_token_reserve"]
    def count(text):
        return token_count(text, tokenizer)
    ranked, edges = retrieval["retrieved"], retrieval["edges"]
    relevant = [t for t in edges if t["source_doc_id"] in ranked]
    reserve = graph_budget if relevant else 0
    _, packed = pack_context(ranked, tokenizer, context_budget - reserve,
                             corpus_by_id=docs)
    facts = []
    header = generation["graph_header"]

    def render(ids, lines):
        blocks = [passage_block(docs[d]) for d in ids]
        if lines:
            blocks.insert(0, header + "\n" + "\n".join(lines))
        return "\n\n".join(blocks)

    for t in relevant:
        if t["source_doc_id"] not in packed:
            continue
        line = verbalize(t)
        proposal = facts + [line]
        if line not in facts and count(header + "\n" + "\n".join(proposal)) <= graph_budget:
            if count(render(packed, proposal)) <= context_budget:
                facts = proposal

    for doc_id in ranked:
        if doc_id in packed:
            continue
        proposal = [d for d in ranked if d in packed or d == doc_id]
        if count(render(proposal, facts)) <= context_budget:
            packed = proposal

    context = render(packed, facts)
    assert count(context) <= context_budget
    return context, packed, facts

def answer_question(question, retrieval, generate, tokenizer, docs, generation):
    context, packed, facts = pack_graph_context(retrieval, tokenizer, docs, generation)
    if not packed:
        answer = {"answer":"", "cited":[], "abstained":True}
        raw = ""
    else:
        prompt = f"CONTEXT:\n{context}\n\nQUESTION:\n{question['question']}\n\nJSON:"
        raw = generate(generation["prompt_text"], prompt, generation["max_new_tokens"])
        answer = parse_grounded_output(raw, packed)

    assert set(answer["cited"]) <= set(packed) <= set(retrieval["retrieved"])
    prediction = {"qid":question["qid"], **answer, "retrieved":retrieval["retrieved"]}
    return {"prediction":prediction, "packed":packed, "graph_facts":facts,
            "context_tokens":token_count(context, tokenizer), "raw":raw}
