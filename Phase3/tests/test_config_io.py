import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from src.config import (
    load_run_configs, validate_config, check_baseline_config, active_runs,
    model_config, build_run_config, build_extraction_config, source_fingerprints,
)
from src.io_utils import save_jsonl, load_jsonl, prepare_folder, append_row


ROOT=Path(__file__).resolve().parents[1]

class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg=load_run_configs(ROOT/"configs/run_configs.yaml")

    def test_expected_runs(self):
        self.assertEqual(len(active_runs(self.cfg)),4)
        self.cfg["execution"]["run_optional"]=False
        self.assertEqual(len(active_runs(self.cfg)),2)

    def test_invalid_yaml_mapping(self):
        with self.assertRaises(ValueError):
            validate_config(None)

    def test_bad_budget_and_top_k(self):
        cfg=deepcopy(self.cfg)
        cfg["generation"]["graph_token_reserve"]=1801
        with self.assertRaises(ValueError):
            validate_config(cfg)
        cfg=deepcopy(self.cfg)
        cfg["retrieval"]["final_k"]=9
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_bad_depth(self):
        self.cfg["runs"]["dev_graphrag_k1"]["depth"]=2
        with self.assertRaises(ValueError):
            validate_config(self.cfg)

    def test_fair_baseline(self):
        gen=self.cfg["generation"]
        base={"settings":{**gen,"enable_thinking":False,
                          "retrieval":{"retrieved_k":10,"rrf_k":60}},
              "models":{"llm":model_config(self.cfg),
                        "embedder":self.cfg["models"]["baseline_embedder"]}}
        check_baseline_config(self.cfg,{"dev":base,"hidden":base})
        base["settings"]["max_context_tokens"]=1799
        with self.assertRaises(ValueError):
            check_baseline_config(self.cfg,{"dev":base})

    def test_run_configs_generated_from_yaml(self):
        h={"corpus":"a","subset":"b"}
        model=model_config(self.cfg)
        a=build_run_config(self.cfg,"dev_graphrag_k1",model,h,{"source":"c"})
        b=build_run_config(self.cfg,"dev_graph_only_k2",model,h,{"source":"c"})
        self.assertEqual(a["settings"]["retrieval"]["depth"],1)
        self.assertEqual(a["settings"]["max_context_tokens"],1800)
        self.assertIsNone(b["settings"]["retrieval"]["rrf_k"])
        self.assertTrue(b["settings"]["retrieval"]["short_graph_only_lists_allowed"])
        self.assertEqual(a["source_sha256"],{"source":"c"})
        e=build_extraction_config(self.cfg,model,h,{"source":"c"})
        self.assertEqual(e["max_new_tokens"],1024)
        self.assertEqual(e["precision_sample_size"],30)

    def test_source_fingerprints(self):
        h=source_fingerprints(ROOT)
        self.assertIn("configs/run_configs.yaml",h)
        self.assertIn("src/knowledge_graph.py",h)
        self.assertTrue(all(len(v)==64 for v in h.values()))

    def test_checkpoint_config_guard(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            prepare_folder(folder,{"k":2})
            prepare_folder(folder,{"k":2})
            with self.assertRaises(ValueError):
                prepare_folder(folder,{"k":1})
            path=folder/"log.jsonl"
            save_jsonl(path,[{"i":1}])
            append_row(path,{"i":2})
            self.assertEqual(load_jsonl(path),[{"i":1},{"i":2}])

    def test_notebook_contract(self):
        n=json.loads((ROOT/"notebooks/Advanced_NLP_Phase3.ipynb").read_text())
        source="\n".join("".join(c["source"]) for c in n["cells"] if c["cell_type"]=="code")
        self.assertIn("from src.knowledge_graph import KnowledgeGraph",source)
        self.assertIn("load_run_configs(CONFIG_PATH)",source)
        self.assertIn('run_system("dev_graphrag_k2")',source)
        for c in n["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),"<cell>","exec")
