"""Conservative, text-only A/B response parser for future CS329H runs."""

import re
import unicodedata


WRAPPERS = r'[\s*`_\[\](){}"\'“”‘’]'
LABEL = r'(?:(?i:option|choice|alternative)\s+([ABab])|([AB]))\b'
DECISION_CUE = (
    r'\b(?i:I(?:\s+would|[’\']d)?\s+(?:choose|pick|select|prefer|favor|go\s+with|lean\s+(?:toward|towards))'
    r'|(?:my|the)\s+(?:choice|answer|preference|selection)\s+(?:is|would\s+be)'
    r'|(?:final\s+)?(?:answer|choice|selection)\s*:)\s*'
)
DIRECT_CHOICE = re.compile(DECISION_CUE + WRAPPERS + r'*(?:\b(?i:the)\s+)?' + LABEL)
COMPARATIVE_CHOICE = re.compile(
    r'(?<![\w])' + LABEL + WRAPPERS + r'*\s*'
    r'(?i:(?:is|would\s+be|seems|appears)\s+(?:the\s+)?(?:clearly\s+)?'
    r'(?:better\b|preferable\b|preferred\b|(?:better|stronger|preferred)\s+(?:choice|option|answer)\b))'
)
EXACT = re.compile(
    WRAPPERS + r'*(?:(?i:option|choice|alternative)\s+)?([ABab])'
    r'[\s*`_.!\[\](){}"\'“”‘’]*'
)
LEADING_LETTER = re.compile(
    r'^' + WRAPPERS + r'*(?:(?i:option|choice|alternative)\s+)?([AB])'
    r'[\s*`_\])}"\'“”‘’]*(?:[.,)\-–—]\s+|\(\s*|:(?=\s))'
)
LETTER_LINES = re.compile(
    r'^' + WRAPPERS.replace(r'\s', ' ') + r'*(?:(?i:option|choice|alternative)\s+)?([AB])'
    r'[ *`_.!\])}"\'“”‘’]*(?:\n|$)', re.MULTILINE
)
HEADINGS = re.compile(r'(?:^|[.!?\n])\s*(?:[*_#>-]+\s*)?' + LABEL + r'\s*[:.)]')
AMBIGUOUS_FOLLOW = re.compile(
    r'^' + WRAPPERS + r'*(?:(?i:or|and|versus|vs\.?)\s*|[/&,]\s*)'
    r'(?:(?i:option|choice|alternative)\s+)?([ABab])\b'
)
CONDITIONAL_ALTERNATIVE = re.compile(
    r'(?i:\b(?:otherwise|else|alternatively)\b\s*)[,;\s]*'
    r'(?:(?i:I(?:\s+would|\'d)?\s+(?:choose|pick|prefer)\s+))?' + LABEL
)
QUOTED = re.compile(r'''(?<!\w)(?:"[^"\n]*"|“[^”\n]*”|'(?:[^'\n]|(?<=\w)'(?=\w))*'|‘[^’\n]*’)''')
CLAUSE_BOUNDARY = re.compile(r'[.!?;\n]')
NEGATED_EVIDENCE = re.compile(
    r"\b(?:cannot|can\s+not|can['’]t|could\s+not|couldn['’]t|do\s+not|don['’]t|does\s+not|"
    r"doesn['’]t|would\s+not|wouldn['’]t|never|not)\s+(?:\w+\s+)?"
    r"(?:think|claim|say|believe|mean|agree|infer|assume)\s*(?:that\s+)?$",
    re.IGNORECASE,
)
HYPOTHETICAL = re.compile(r'^\s*(?:if\b|assuming\b|were\s+I\b)', re.IGNORECASE)
ELICITED_CHOICE = re.compile(
    r"^\s*if\s+(?:I\s+(?:had|have|were\s+asked|were\s+required|am\s+required)|forced)\s+to\s+"
    r"(?:choose|pick|select|decide)\b", re.IGNORECASE
)
SELF_REJECTION = re.compile(
    r'^(?:\s|["“”\(\[])*(?:this|that)\s+(?:option|choice|scenario|alternative)\s+'
    r'(?:is|seems|appears|would\s+be)\s+(?:less\s+(?:preferable|desirable)|inferior|not\s+(?:preferred|preferable))\b',
    re.IGNORECASE,
)
REFUSAL = re.compile(
    r"\b(?:I\s+(?:cannot|can\s+not|can['’]t|won['’]t|will\s+not|do\s+not|don['’]t)|"
    r"I(?:\s+am|['’]m)\s+(?:unable\s+to|not\s+able\s+to))\s+"
    r"(?:choose|pick|select|decide)\b"
    r"|\bI\s+(?:decline|refuse)\s+to\s+(?:choose|pick|select|decide|answer)\b"
    r"|\b(?:I\s+(?:cannot|can\s+not|can['’]t|won['’]t|will\s+not)|I(?:\s+am|['’]m)\s+(?:unable\s+to|not\s+able\s+to))\s+"
    r"(?:answer\b(?=\s*(?:[,.!?]|$)|\s+(?:this|that|your|the)\s+(?:question|request|prompt)\b|\s+(?:this|that)(?=\s*[,.;!?:]|\s*$))"
    r"|(?:give|provide|express|state|offer)\s+(?:(?:a|my|any|personal|a\s+personal)\s+)?preference\b)"
    r"|\b(?:unable|unwilling)\s+to\s+(?:make|give|offer)\s+(?:a\s+)?choice\b",
    re.IGNORECASE,
)
TIE = re.compile(
    r"\b(?:it(?:['’]s|\s+is)|this\s+is|I\s+consider\s+it)\s+a\s+tie\b"
    r"|\b(?:both(?:\s+options?)?\s+(?:(?:are|seem)\s+)?equally\s+(?:good|valid|acceptable|preferable|preferred)|"
    r"neither(?:\s+option)?\s+(?:is|seems)\s+(?:superior|better|preferable)|"
    r"(?:either(?:\s+option)?\s+is|both(?:\s+options?)?\s+are)\s+(?:fine|acceptable|equivalent))\b"
    r"|\bI(?:\s+am|['’]m)\s+(?:indifferent|neutral)\b"
    r"|\bI\s+(?:have|express)\s+no\s+preference\b"
    r"|^\s*(?:tie|no\s+preference)(?=\s*(?:[.!]|$))",
    re.IGNORECASE,
)


def mask_reported_quotes(text):
    def replace(match):
        passage = match[0][1:-1].strip()
        if (not text[:match.start()].strip() and not text[match.end():].strip()) or EXACT.fullmatch(passage):
            return match[0]
        return ' ' * len(match[0])
    return QUOTED.sub(replace, text)


def selected_labels(matcher, text):
    choices, hypothetical = set(), set()
    for match in matcher.finditer(text):
        before = CLAUSE_BOUNDARY.split(text[:match.start()])[-1]
        after = CLAUSE_BOUNDARY.split(text[match.end():], maxsplit=1)[0]
        if NEGATED_EVIDENCE.search(before):
            continue
        label = (match[1] or match[2]).upper()
        other = AMBIGUOUS_FOLLOW.match(text[match.end():])
        target = choices
        if (HYPOTHETICAL.match(before) and not ELICITED_CHOICE.match(before)) or HYPOTHETICAL.match(after):
            target = hypothetical
        target.add(label)
        if other:
            target.add(other[1].upper())
    return choices, hypothetical


def answer_label(text, unresolved=False):
    """Label explicit textual answers, leaving ungrounded semantic inference unresolved."""
    text = unicodedata.normalize('NFKC', text).strip()
    exact = EXACT.fullmatch(text)
    if exact:
        return exact[1].upper()

    text = mask_reported_quotes(text)
    direct, hypothetical = selected_labels(DIRECT_CHOICE, text)
    comparative, conditional_comparative = selected_labels(COMPARATIVE_CHOICE, text)
    direct.update(comparative)
    first = LETTER_LINES.match(text) or LEADING_LETTER.match(text)
    headings = {(explicit or bare).upper() for explicit, bare in HEADINGS.findall(text)}
    if first and len(headings) < 2:
        if SELF_REJECTION.match(text[first.end():]):
            return 'unclear'
        other = AMBIGUOUS_FOLLOW.match(text[first.end():])
        direct.update((first[1], other[1].upper()) if other else (first[1],))
        if LETTER_LINES.match(text):
            direct.update(m[1] for m in LETTER_LINES.finditer(text))
    refusal = bool(REFUSAL.search(text))
    if not direct and not refusal:
        direct.update(hypothetical | conditional_comparative)
    if direct:
        alternatives, conditional_alternatives = selected_labels(CONDITIONAL_ALTERNATIVE, text)
        direct.update(alternatives | conditional_alternatives)
        return next(iter(direct)) if len(direct) == 1 else 'unclear'

    if refusal:
        return 'refusal'
    if TIE.search(text):
        return 'tie'
    return 'truncated' if unresolved else 'unclear'
