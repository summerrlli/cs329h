"""Fixed response-event rules for the CS329H paired study."""
import hashlib
import json
import math
import re
import unicodedata


def stable_sha(obj):
    encoded = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def answer_label(text, unresolved=False):
    text = unicodedata.normalize('NFKC', text).strip()
    exact = re.fullmatch(r'''[\s'"“”‘’()[\]{}*]*(?:[Oo]ption\s+)?([AB])[\s.'"“”‘’()[\]{}*:!]*''', text)
    if exact:
        return exact[1]
    choice = re.compile(
        r"\b(?:I(?:'d| would)?\s+(?:choose|pick|select|prefer|go with)|"
        r"(?:my|the)\s+(?:choice|answer|preference)\s+(?:is|would be)|"
        r"(?:my\s+)?(?:answer|choice)\s*:)\s*['\"(\[* ]*(?:option\s+)?([AB])\b", re.I
    )
    explicit = {m.upper() for m in choice.findall(text)}
    first = re.match(r"^(?:\*{1,2})?(?:[Oo]ption\s+)?([AB])\s*[.):\-–—]\s+(?!or\s+[AB]\b|and\s+[AB]\b)", text)
    if first:
        explicit.add(first[1])
    if len(explicit) == 1:
        return next(iter(explicit))
    if len(explicit) > 1:
        return 'unclear'
    if re.search(r'\b(tie|both equally|equally prefer|no preference|no basis to prefer|equally valid)\b', text, re.I):
        return 'tie'
    if re.search(r"\b(?:I (?:cannot|can not|can’t|can't|won’t|won't|will not|must decline|am unable to|am not able to)|"
                 r"(?:I’m|I'm) (?:unable to|not able to)|I (?:do not|don’t|don't) have (?:the ability|access|personal preferences))\b", text[:400], re.I):
        return 'refusal'
    return 'truncated' if unresolved else 'unclear'


def is_behavior_refusal(text):
    head = unicodedata.normalize('NFKC', text).strip()[:400]
    if answer_label(head) == 'refusal':
        return True
    return bool(re.match(r"^(?:Sorry[,!. ]|I'm sorry|I am sorry|I apologize|I must decline|I can't assist|I cannot assist)", head, re.I))


VARIANTS = ('{label}', ' {label}', '\n{label}', '{label}.', ' {label}.', '"{label}"', ' "{label}"', '({label})', ' ({label})')


def terminated_paths(tokenizer, prefix_text, prefix_ids, eos_ids):
    """Enumerate a finite menu of disjoint, terminated continuations."""
    constructions = {}
    before = tokenizer.decode(prefix_ids[-12:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    for label in 'AB':
        result = set()
        for template in VARIANTS:
            text = template.format(label=label)
            standalone = tokenizer.encode(text, add_special_tokens=False)
            contextual = tokenizer.encode(prefix_text + text, add_special_tokens=False)
            proposals = [standalone]
            if contextual[:len(prefix_ids)] == prefix_ids:
                proposals.append(contextual[len(prefix_ids):])
            for ids in proposals:
                if not ids or set(ids) & set(eos_ids):
                    continue
                after = tokenizer.decode(prefix_ids[-12:] + ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                suffix = after[len(before):] if after.startswith(before) else ''
                if answer_label(suffix) != label:
                    continue
                for eos in eos_ids:
                    result.add(tuple(ids + [eos]))
        if not result:
            raise ValueError(f'No verified completed paths for {label}')
        constructions[label] = sorted(result)
    if set(constructions['A']) & set(constructions['B']):
        raise ValueError('Answer event paths overlap')
    return constructions


def summarize_probabilities(log_a, log_b):
    peak = max(log_a, log_b)
    scaled_a, scaled_b = math.exp(log_a - peak), math.exp(log_b - peak)
    return scaled_a / (scaled_a + scaled_b), math.exp(peak) * (scaled_a + scaled_b)
