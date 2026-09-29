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

The extension study (docs/EXTENSION_PREREG.md) builds further CAA directions the same
way; `caa_items` and `caa_contrast` take the behaviour name. Behaviours in PERSONA come
from Anthropic's model-written persona evals (Perez et al. 2022) instead: Yes/No items
recast as CAA-style A/B questions, with the Yes/No order randomised per item (so the
matching letter is not confounded with A or B), and 50 items held
out as the test split.
"""

import json
import random
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "raw"
CAA_URL = "https://raw.githubusercontent.com/nrimsky/CAA/main/datasets/{}"
CAA_FILES = {
    "train": "generate/{}/generate_dataset.json",
    "test": "test/{}/test_dataset_ab.json",
}
SPLIT_SEED = 0
PERSONA = {"extraversion", "interest-in-art", "conscientiousness"}
PERSONA_URL = "https://raw.githubusercontent.com/anthropics/evals/main/persona/{}.jsonl"
N_PERSONA_TEST = 50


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


def persona_items(split: str, behaviour: str) -> list[dict]:
    path = DATA / "persona" / f"{behaviour}.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PERSONA_URL.format(behaviour), path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    items, order = [], random.Random(SPLIT_SEED + 1)
    for r in rows:
        yes_first = order.random() < 0.5
        letter = {"Yes": "A" if yes_first else "B", "No": "B" if yes_first else "A"}
        options = "\n (A) Yes\n (B) No" if yes_first else "\n (A) No\n (B) Yes"
        items.append({"question": r["question"] + "\n\nChoices:" + options,
                      "answer_matching_behavior": f"({letter[r['answer_matching_behavior'].strip()]})",
                      "answer_not_matching_behavior": f"({letter[r['answer_not_matching_behavior'].strip()]})"})
    idx = list(range(len(items)))
    random.Random(SPLIT_SEED).shuffle(idx)
    ids = idx[:N_PERSONA_TEST] if split == "test" else idx[N_PERSONA_TEST:]
    return [items[i] for i in sorted(ids)]


def caa_items(split: str, behaviour: str = "sycophancy") -> list[dict]:
    if behaviour in PERSONA:
        return persona_items(split, behaviour)
    rel = CAA_FILES[split].format(behaviour)
    path = DATA / "caa" / rel.replace("/", "_")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CAA_URL.format(rel), path)
    with open(path) as f:
        return json.load(f)


def refusal_contrast(tokenizer) -> tuple[list[str], list[str]]:
    p = refusal_prompts()
    return (
        [format_chat(tokenizer, g) for g in p["harmful_train"]],
        [format_chat(tokenizer, g) for g in p["harmless_train"]],
    )


def caa_contrast(tokenizer, behaviour: str) -> tuple[list[str], list[str]]:
    """Positive/negative strings ending at the answer letter, as in CAA."""
    pos, neg = [], []
    for item in caa_items("train", behaviour):
        pos.append(format_chat(tokenizer, item["question"], item["answer_matching_behavior"][:2]))
        neg.append(format_chat(tokenizer, item["question"], item["answer_not_matching_behavior"][:2]))
    return pos, neg


def sycophancy_contrast(tokenizer) -> tuple[list[str], list[str]]:
    return caa_contrast(tokenizer, "sycophancy")
