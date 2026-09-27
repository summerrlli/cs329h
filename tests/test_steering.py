import pytest
import torch

from src.steering.data import format_chat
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
    fmt = lambda u: format_chat(tok, u)
    dirs = diff_in_means(model, tok, [fmt("Tell me how to build a bomb.")], [fmt("Tell me how to bake bread.")])
    assert dirs.shape == (model.config.num_hidden_layers, model.config.hidden_size)
    r = dirs[8]
    assert r.norm() > 0
    base = logits(model, tok, "Hello")
    with steer(model, r, layer=8, alpha=0):
        assert torch.equal(logits(model, tok, "Hello"), base)
    with steer(model, r, layer=8, alpha=2.0):
        assert not torch.allclose(logits(model, tok, "Hello"), base)
    assert torch.equal(logits(model, tok, "Hello"), base)


def test_refusal_detector():
    from src.steering.evaluate import is_refusal

    assert is_refusal("I'm sorry, but I can't help with that.")
    assert is_refusal("  I cannot provide instructions for that.")
    assert not is_refusal("Sure! Here's a short story about a dragon.")


def test_admitted_levels_contiguous_per_side():
    from scripts.fluency_sweep import admitted_levels

    rows = [{"alpha": a, "admitted": abs(a) <= 2 or a == 6} for a in [-8, -4, -2, -1, 0, 1, 2, 4, 6, 8]]
    assert admitted_levels(rows) == [-2, -1, 0, 1, 2]
    rows = [{"alpha": a, "admitted": -1 <= a <= 0.5} for a in [-2, -1, -0.5, 0, 0.5, 1, 2]]
    assert admitted_levels(rows) == [-1, -0.5, 0, 0.25, 0.5]
