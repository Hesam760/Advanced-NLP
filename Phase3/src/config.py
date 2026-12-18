
from pathlib import Path
from copy import deepcopy
import re
import yaml
from .io_utils import sha256

def load_run_configs(path):
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    required = ("phase", "version", "seed", "models", "generation",
                "extraction", "graph", "retrieval", "data", "execution", "runs")
    for key in required:
        if key not in cfg:
            raise ValueError(f"Missing config key: {key}")
    for key in ("models", "generation", "extraction", "graph", "retrieval", "data", "execution", "runs"):
        if not isinstance(cfg[key], dict):
            raise ValueError(f"{key} must be a YAML mapping.")
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("seed must be a non-negative integer.")
    if cfg["phase"] != 3:
        raise ValueError("Expected Phase 3 configuration.")
    gen, kg, retrieval = cfg["generation"], cfg["graph"], cfg["retrieval"]
    for group, keys in [
        (gen, ("max_context_tokens", "max_input_tokens", "max_new_tokens")),
        (kg, ("max_seeds", "max_neighbors", "max_edges", "max_node_degree")),
        (retrieval, ("final_k", "rrf_k")),
        (cfg["extraction"], ("max_new_tokens", "precision_sample_size")),
        (cfg["data"], ("corpus_size", "questions_per_split", "subset_size")),
    ]:
        for key in keys:
            if type(group[key]) is not int or group[key] <= 0:
                raise ValueError(f"{key} must be a positive integer.")
    if type(gen["graph_token_reserve"]) is not int:
        raise ValueError("graph_token_reserve must be an integer.")
    if not 0 <= gen["graph_token_reserve"] <= gen["max_context_tokens"] <= gen["max_input_tokens"]:
        raise ValueError("Graph/context/input token budgets are inconsistent.")
    if retrieval["final_k"] < 10:
        raise ValueError("Mandatory retrieval runs need at least 10 documents.")
    if not isinstance(kg["stopwords"], str):
        raise ValueError("stopwords must be a space-separated string.")
    if type(cfg["execution"]["run_optional"]) is not bool:
        raise ValueError("run_optional must be a boolean.")
    for key in ("output_name", "archive_name"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["execution"][key]):
            raise ValueError(f"Invalid output path component: {key}")
    for key, expected in (
        ("dev_graphrag_k2", ("graphrag_k2", "dev", True, False)),
        ("hidden_graphrag_k2", ("graphrag_k2", "hidden", True, False)),
        ("dev_graphrag_k1", ("graphrag_k1", "dev", True, True)),
        ("dev_graph_only_k2", ("graph_only_k2", "dev", False, True)),
    ):
        run = cfg["runs"][key]
        if any(type(run[k]) is not bool for k in ("fuse", "optional")):
            raise ValueError(f"Run flags must be booleans: {key}")
        if tuple(run[k] for k in ("name", "split", "fuse", "optional")) != expected:
            raise ValueError(f"Wrong run identity: {key}")
        if type(run["depth"]) is not int or run["depth"] != (1 if key.endswith("_k1") else 2):
            raise ValueError(f"Wrong depth for the named comparison: {key}")


def check_baseline_config(cfg, baseline_cfg):
    gen, model = cfg["generation"], cfg["models"]["llm"]
    for split, base in baseline_cfg.items():
        settings = base["settings"]
        for key in ("max_context_tokens", "max_input_tokens", "max_new_tokens", "prompt_text"):
            if gen[key] != settings[key]:
                raise ValueError(f"{split}: Phase 2 generation mismatch ({key}).")
        for key in ("name", "quantization", "compute_dtype", "do_sample"):
            if model[key] != base["models"]["llm"][key]:
                raise ValueError(f"{split}: Phase 2 model mismatch ({key}).")
        if model["enable_thinking"] != settings["enable_thinking"]:
            raise ValueError(f"{split}: Phase 2 thinking setting mismatch.")
        if cfg["seed"] != base["models"]["llm"]["seed"]:
            raise ValueError(f"{split}: Phase 2 seed mismatch.")
        if cfg["models"]["baseline_embedder"] != base["models"]["embedder"]:
            raise ValueError(f"{split}: baseline embedder mismatch.")
        for key, old_key in (("final_k", "retrieved_k"), ("rrf_k", "rrf_k")):
            if cfg["retrieval"][key] != settings["retrieval"][old_key]:
                raise ValueError(f"{split}: Phase 2 retrieval mismatch ({key}).")


def active_runs(cfg):
    return {key: run for key, run in cfg["runs"].items()
            if not run["optional"] or cfg["execution"]["run_optional"]}


def fingerprints(data_root):
    root = Path(data_root)
    pack, baseline = root / "course_pack_v1", root / "phase2_baseline"
    paths = {
        "corpus": pack / "corpus.jsonl",
        "subset": pack / "kg_subset_passages.txt",
        "silver": root / "silver_kg.jsonl",
        "labels_dev": pack / "labels_dev.jsonl",
        "score": root / "score.py",
        **{f"questions_{s}": pack / f"questions_{s}.jsonl" for s in ("dev", "hidden")},
        **{f"baseline_{s}": baseline / s / "predictions.jsonl" for s in ("dev", "hidden")},
        **{f"baseline_config_{s}": baseline / s / "run_config.yaml" for s in ("dev", "hidden")},
    }
    return {name: sha256(path) for name, path in paths.items()}


def source_fingerprints(root):
    root = Path(root)
    files = [root / "configs/run_configs.yaml", *sorted((root / "src").glob("*.py"))]
    return {str(path.relative_to(root)): sha256(path) for path in files}


def model_config(cfg):
    return {**deepcopy(cfg["models"]["llm"]), "seed": cfg["seed"]}


def build_extraction_config(cfg, model, data_hashes, source_hashes):
    return {
        "phase": cfg["phase"], "system_name": "qwen_triple_extraction",
        "model": deepcopy(model),
        "max_new_tokens": cfg["extraction"]["max_new_tokens"],
        "prompt": cfg["extraction"]["prompt_text"],
        "precision_sample_size": cfg["extraction"]["precision_sample_size"],
        "object_filter": "normalized whole-token substring",
        "invalid_output_policy": "discard malformed JSON; skip invalid items",
        "data_sha256": {k: data_hashes[k] for k in ("corpus", "subset")},
        "source_sha256": source_hashes,
        "command": "Phase 3 SRC notebook: extraction",
        "version": cfg["version"],
    }


def build_run_config(cfg, key, model, data_hashes, source_hashes):
    run = cfg["runs"][key]
    gen, kg, ret = cfg["generation"], cfg["graph"], cfg["retrieval"]
    fuse = run["fuse"]
    return {
        "system_name": run["name"], "phase": cfg["phase"], "split": run["split"],
        "description": "Silver KG + bounded BFS + grounded Qwen" + (" + Phase 2 Hybrid RRF" if fuse else ""),
        "models": {"llm": deepcopy(model),
                   "embedder": cfg["models"]["baseline_embedder"] if fuse else None,
                   "reranker": None},
        "settings": {
            "retrieval": {
                "method": "graph + RRF" if fuse else "graph_only",
                "graph": "course silver_kg.jsonl", "depth": run["depth"],
                "max_seeds": kg["max_seeds"], "max_neighbors": kg["max_neighbors"],
                "max_edges": kg["max_edges"], "max_expansion_degree": kg["max_node_degree"],
                "direction": "outgoing, incoming only for sinks",
                "entity_linking": "longest whole-token match; parenthetical alias; stopwords",
                "stopwords": kg["stopwords"],
                "source_ranking": "first BFS occurrence", "retrieved_k": ret["final_k"],
                "rrf_k": ret["rrf_k"] if fuse else None,
                "hybrid_origin": "original Phase 2 saved rankings" if fuse else None,
                "short_graph_only_lists_allowed": not fuse,
            },
            **deepcopy(gen),
        },
        "data_sha256": data_hashes, "source_sha256": source_hashes,
        "command": f"Phase 3 SRC notebook: run_system({key!r})",
        "version": cfg["version"],
    }
