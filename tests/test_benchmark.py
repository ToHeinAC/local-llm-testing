import json

from llm_bench.benchmark import BenchmarkResult


def test_save_flattens_namespaced_model_names(tmp_path):
    r = BenchmarkResult(model_name="LiquidAI/lfm2.5-1.2b-instruct:latest", duration_s=30, started_at=1788346630)
    path = r.save(tmp_path)

    assert path.parent == tmp_path                       # no accidental subdirectory
    assert "/" not in path.name
    assert json.loads(path.read_text())["model_name"] == "LiquidAI/lfm2.5-1.2b-instruct:latest"


def test_save_keeps_plain_names_unchanged(tmp_path):
    r = BenchmarkResult(model_name="gemma3:4b", duration_s=30, started_at=1788345941)
    assert r.save(tmp_path).name == "gemma3:4b_1788345941.json"


def test_save_creates_missing_results_dir(tmp_path):
    r = BenchmarkResult(model_name="A", duration_s=30, started_at=0)
    assert r.save(tmp_path / "nested" / "results").exists()
