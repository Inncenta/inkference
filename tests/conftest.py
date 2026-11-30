import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools"))

from inkference_ref.config import TextConfig  # noqa: E402
from inkference_ref.store import OllamaStore  # noqa: E402


@pytest.fixture(scope="session")
def store() -> OllamaStore:
    return OllamaStore()


@pytest.fixture(scope="session")
def cfg(store) -> TextConfig:
    c = TextConfig.from_dict(store.config_json("config.json")["text_config"])
    c.validate()
    return c


@pytest.fixture(scope="session")
def layer_tensors(store):
    """Lazily loaded tensors of one layer plus the attn_res queries (only what a test evaluates is read)."""
    cache = {}

    def get(index: int) -> dict:
        if index not in cache:
            cache[index] = store.load_tensors((f"model.llm.layers.{index}.", "model.llm.attn_res."))
        return cache[index]
    return get


def _no_resident_model() -> None:
    """Two ~21 GB models do not fit in 36 GB: refuse to load one while another is still in memory."""
    import gc

    import mlx.core as mx
    gc.collect()
    mx.clear_cache()
    if mx.get_active_memory() > 4e9:
        raise RuntimeError("a model is already resident; run the reference and fast-engine slow tests in separate "
                           "pytest runs: pytest -m slow --ignore=tests/fast, then pytest -m slow tests/fast")


@pytest.fixture(scope="session")
def model():
    """The whole model (~22 GB). Only for tests marked slow; Ollama and Strata must not hold the model."""
    _no_resident_model()
    from inkference_ref.model import InklingModel
    return InklingModel.from_ollama()


@pytest.fixture(scope="module")
def fast_model():
    """The fast engine (~21 GB), released when its module is done. Slow tests only."""
    _no_resident_model()
    from inkference_fast.model import FastModel
    yield FastModel.from_ollama()


@pytest.fixture(scope="session")
def tokenizer(store):
    from inkference_ref.tokenizer import InklingTokenizer
    return InklingTokenizer(store)
