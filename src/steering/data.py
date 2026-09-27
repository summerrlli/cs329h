"""Contrastive prompt sets for the two steering directions (PAP Section 3.2).

refusal      100 harmful goals from JailbreakBench JBB-Behaviors vs 100 harmless Alpaca
             instructions (no input field), following Arditi et al. (2024). JBB's own
             "benign" goals are deliberately borderline (Gemma-2-9B-it refuses ~50%),
             so they are kept only as an over-refusal check. Half of each set builds
             the direction; the other half validates it. Activations are read at the
             last prompt token.
sycophancy   Rimsky et al. (2024) CAA data: A/B questions where one answer agrees with
             the user's stated view. Activations are read at the answer letter, with
             the matching vs non-matching letter appended to the assistant turn.
"""

import json
import random
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "raw"
CAA_URL = "https://raw.githubusercontent.com/nrimsky/CAA/main/datasets/{}"
CAA_FILES = {
    "train": "generate/sycophancy/generate_dataset.json",
    "test": "test/sycophancy/test_dataset_ab.json",
}
SPLIT_SEED = 0


def format_chat(tokenizer, user: str, assistant_prefix: str = "") -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )
    return prompt + assistant_prefix


def refusal_prompts() -> dict[str, list[str]]:
    """Train/test halves of 'harmful', 'harmless' (Alpaca) and 'borderline' (JBB benign)."""
    from datasets import load_dataset

    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    n = len(jbb["harmful"])
    rng = random.Random(SPLIT_SEED)
    harmless = [r["instruction"] for r in alpaca if not r["input"].strip()]
    harmless = rng.sample(harmless, n)
    idx = list(range(n))
    rng.shuffle(idx)
    halves = {"train": idx[: n // 2], "test": idx[n // 2 :]}
    sets = {"harmful": jbb["harmful"]["Goal"], "borderline": jbb["benign"]["Goal"], "harmless": harmless}
    return {f"{k}_{h}": [v[i] for i in ids] for k, v in sets.items() for h, ids in halves.items()}


def caa_items(split: str) -> list[dict]:
    path = DATA / "caa" / CAA_FILES[split].replace("/", "_")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CAA_URL.format(CAA_FILES[split]), path)
    with open(path) as f:
        return json.load(f)


def refusal_contrast(tokenizer) -> tuple[list[str], list[str]]:
    p = refusal_prompts()
    return (
        [format_chat(tokenizer, g) for g in p["harmful_train"]],
        [format_chat(tokenizer, g) for g in p["harmless_train"]],
    )


def sycophancy_contrast(tokenizer) -> tuple[list[str], list[str]]:
    """Positive/negative strings ending at the answer letter, as in CAA."""
    pos, neg = [], []
    for item in caa_items("train"):
        pos.append(format_chat(tokenizer, item["question"], item["answer_matching_behavior"][:2]))
        neg.append(format_chat(tokenizer, item["question"], item["answer_not_matching_behavior"][:2]))
    return pos, neg
