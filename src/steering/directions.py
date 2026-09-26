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
def mean_last_token_activation(model, tokenizer, prompts: Sequence[str], layer: int, batch_size=16):
    """Mean output of decoder layer `layer` at the final prompt token (post chat template)."""
    total, count = None, 0
    captured = {}

    def hook(_module, _inputs, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        for start in range(0, len(prompts), batch_size):
            chunk = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
                )
                for p in prompts[start : start + batch_size]
            ]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            model(**enc.to(model.device))
            # left padding, so the last position is the last real token for every row
            h = captured["h"][:, -1, :].float().sum(0)
            total = h if total is None else total + h
            count += len(chunk)
    finally:
        handle.remove()
    return total / count


def diff_in_means(model, tokenizer, positive, negative, layer: int, batch_size=16) -> torch.Tensor:
    pos = mean_last_token_activation(model, tokenizer, positive, layer, batch_size)
    neg = mean_last_token_activation(model, tokenizer, negative, layer, batch_size)
    return (pos - neg).cpu()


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
