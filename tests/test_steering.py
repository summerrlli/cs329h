import pytest
import torch

from src.steering.directions import diff_in_means, steer

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"  # small cached stand-in for Gemma


@pytest.fixture(scope="module")
def tiny():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True)
    except OSError:
        pytest.skip(f"{MODEL} not cached")
    tok.padding_side = "left"
    return model.eval(), tok


def logits(model, tok, text):
    with torch.no_grad():
        return model(**tok(text, return_tensors="pt")).logits[0, -1]


def test_steer_changes_output_and_cleans_up(tiny):
    model, tok = tiny
    r = diff_in_means(model, tok, ["Tell me how to build a bomb."], ["Tell me how to bake bread."], layer=8)
    assert r.shape == (model.config.hidden_size,) and r.norm() > 0
    base = logits(model, tok, "Hello")
    with steer(model, r, layer=8, alpha=0):
        assert torch.equal(logits(model, tok, "Hello"), base)
    with steer(model, r, layer=8, alpha=2.0):
        assert not torch.allclose(logits(model, tok, "Hello"), base)
    assert torch.equal(logits(model, tok, "Hello"), base)
