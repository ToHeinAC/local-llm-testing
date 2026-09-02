from unittest.mock import MagicMock, patch

from llm_bench.llm_runner import probe_served_model
from llm_bench.models import ModelConfig

CFG = ModelConfig(name="x", base_url="http://localhost:8080/v1", model="whatever")


def _resp(ok=True, payload=None):
    r = MagicMock()
    r.ok = ok
    r.json.return_value = payload or {}
    return r


def test_probe_returns_id_for_single_model_endpoint():
    """llama-server serves exactly one model and ignores the requested id,
    so whatever it lists is what you actually get."""
    payload = {"data": [{"id": "../../models/Qwen3.8-27B-UD-Q4_K_XL.gguf"}]}
    with patch("llm_bench.llm_runner.requests.get", return_value=_resp(payload=payload)):
        assert probe_served_model(CFG) == "../../models/Qwen3.8-27B-UD-Q4_K_XL.gguf"


def test_probe_returns_none_for_multi_model_endpoint():
    """Ollama/vLLM list many models and route by the requested id, so there
    is nothing to disambiguate."""
    payload = {"data": [{"id": "gemma4:e4b"}, {"id": "qwen3:8b"}]}
    with patch("llm_bench.llm_runner.requests.get", return_value=_resp(payload=payload)):
        assert probe_served_model(CFG) is None


def test_probe_returns_none_on_error():
    with patch("llm_bench.llm_runner.requests.get", return_value=_resp(ok=False)):
        assert probe_served_model(CFG) is None


def test_probe_returns_none_on_connection_failure():
    import requests

    with patch("llm_bench.llm_runner.requests.get", side_effect=requests.RequestException("boom")):
        assert probe_served_model(CFG) is None
