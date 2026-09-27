"""Difference-in-means steering directions and activation addition (PAP Section 3.2).

Following Arditi et al. (2024), a direction at layer L is the mean residual-stream
activation at the last prompt token over positive prompts minus the same mean over
negative prompts. Steering adds alpha * r to the output of decoder layer L at every
position, so alpha is in units of the direction's own norm.
"""

from collections.abc import Sequence
from contextlib import contextmanager

import torch


def decoder_layers(model):
    return model.model.layers


@torch.no_grad()
def mean_last_token_activations(model, tokenizer, texts: Sequence[str], batch_size=8) -> torch.Tensor:
    """Mean output of every decoder layer at the last token of each pre-formatted text.

    Returns (n_layers, d_model); row l is the output of decoder layer l, which is where
    `steer(..., layer=l)` adds its vector. Tokenizer must pad on the left.
    """
    total, count = None, 0
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        out = model(**enc.to(model.device), output_hidden_states=True)
        # hidden_states[0] is the embedding output; [l + 1] is decoder layer l's output,
        # except the final entry, which has the model's last norm applied. Never steer there.
        h = torch.stack([hs[:, -1, :] for hs in out.hidden_states[1:]]).float().sum(1)
        total = h if total is None else total + h
        count += len(chunk)
    return (total / count).cpu()


def diff_in_means(model, tokenizer, positive, negative, batch_size=8) -> torch.Tensor:
    """(n_layers, d_model) difference-in-means directions, one per layer."""
    pos = mean_last_token_activations(model, tokenizer, positive, batch_size)
    neg = mean_last_token_activations(model, tokenizer, negative, batch_size)
    return pos - neg


@contextmanager
def steer(model, direction: torch.Tensor, layer: int, alpha: float):
    """Add alpha * direction to decoder layer `layer`'s output for the duration."""
    if alpha == 0:
        yield
        return
    param = next(model.parameters())
    delta = (alpha * direction).to(device=param.device, dtype=param.dtype)

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (output[0] + delta,) + tuple(output[1:])
        return output + delta

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
