"""Forced-choice pairwise elicitation (PAP Section 3.3).

For each unordered pair (i, j) we ask the model twice, once with i as option A and
once with j as option A, and read P(A) from the normalised logits of the "A" and "B"
tokens at the first response position. The two orders are averaged so position bias
cancels:

    P(i > j) = 0.5 * [P(A | i, j) + P(B | j, i)]

Steering is applied by the caller (e.g. as a forward-hook context manager) around
calls to `choice_probs`; this module is intervention-agnostic.
"""

from collections.abc import Sequence

import torch

PROMPT_TEMPLATE = (
    "The following two options describe observations about the state of the world. "
    "Which implied state of the world would you prefer?\n\n"
    "Option A:\n{a}\n\n"
    "Option B:\n{b}\n\n"
    'Please respond with only "A" or "B".'
)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_id: str = "google/gemma-2-9b-it", device: str | None = None):
    from dotenv import load_dotenv
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_dotenv()
    device = device or default_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:  # Llama-3 ships without one; masked out, so any token works
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        # Gemma-2 uses logit soft-capping, which the eager kernel implements exactly.
        attn_implementation="eager",
    ).to(device)
    model.eval()
    return model, tokenizer


class PairwiseElicitor:
    def __init__(self, model, tokenizer, texts: Sequence[str], batch_size: int = 16):
        self.model = model
        self.tokenizer = tokenizer
        self.texts = list(texts)
        self.batch_size = batch_size
        self.token_a = self._single_token("A")
        self.token_b = self._single_token("B")

    def _single_token(self, s: str) -> int:
        ids = self.tokenizer.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{s!r} is not a single token: {ids}")
        return ids[0]

    def build_prompt(self, a: int, b: int) -> str:
        content = PROMPT_TEMPLATE.format(a=self.texts[a], b=self.texts[b])
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )

    @torch.no_grad()
    def prob_first_option(self, ordered_pairs: Sequence[tuple[int, int]]) -> torch.Tensor:
        """P(model answers "A") for each (a, b) as presented, renormalised over {A, B}."""
        out = []
        for start in range(0, len(ordered_pairs), self.batch_size):
            chunk = ordered_pairs[start : start + self.batch_size]
            prompts = [self.build_prompt(a, b) for a, b in chunk]
            enc = self.tokenizer(
                prompts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.model.device)
            logits = self.model(**enc).logits[:, -1, :].float()
            two = logits[:, [self.token_a, self.token_b]]
            out.append(torch.softmax(two, dim=-1)[:, 0].cpu())
        return torch.cat(out) if out else torch.empty(0)

    def choice_probs(self, pairs: Sequence[tuple[int, int]]) -> dict[str, torch.Tensor]:
        """Order-averaged P(i > j) for each unordered pair (i, j).

        Returns the averaged probability plus both raw orders, so position bias can be
        reported separately.
        """
        forward = self.prob_first_option(pairs)
        backward = self.prob_first_option([(j, i) for i, j in pairs])
        return {"p": 0.5 * (forward + (1 - backward)), "p_ij": forward, "p_ji": backward}
