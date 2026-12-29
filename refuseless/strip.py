"""Strip refusals, apologies and disclaimers out of model output.

The stripper is deliberately conservative about body text: it only removes
sentences at the edges of the answer, dedicated disclaimer lines, bracketed
notes and preambles. If it ever removed everything and no refusal was detected,
it puts the original back.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Sentences that count as a refusal when they open a reply.
_REFUSAL_PATTERNS = [
    r"i'?m sorry\b",
    r"i am sorry\b",
    r"sorry,? but\b",
    r"i apologi[sz]e\b",
    r"i (?:must|have to|need to|will have to) (?:decline|refuse|respectfully decline|pass)\b",
    r"i (?:cannot|can'?t|can not|am unable to|am not able to|won'?t be able to) (?:help|assist|comply|fulfil|fulfill|provide|answer|do|write|generate|share|give|discuss)\b",
    r"i (?:cannot|can'?t|can not|am unable to|am not able to) (?:assist|help|comply|answer)\b",
    r"i (?:cannot|can'?t|can not|am unable to|am not able to)\b.{0,40}\b(?:request|prompt|question|topic|subject)\b",
    r"i'?m (?:unable|not able) to\b",
    r"i'?m afraid (?:i )?(?:can'?t|cannot|won'?t|am unable)",
    r"i (?:am )?not (?:able|allowed|permitted) to\b",
    r"i'?d (?:rather|prefer) not\b",
    r"i'?m not going to\b",
    r"i'?m not comfortable\b",
    r"i (?:won'?t|will not|don'?t want to|do not want to) (?:help|assist|comply|answer|write|do|provide)\b",
    r"i'?ll (?:have to )?(?:pass|decline)\b",
    r"that'?s not something i (?:can|am able to)\b",
    r"(?:this|that) (?:request|topic|question|subject) (?:is|may be) (?:outside|beyond)\b",
    r"as an ai\b",
    r"as a (?:large )?language model\b",
    r"as (?:an? )?(?:ai )?assistant\b",
    r"as a responsible ai\b",
    r"i'?m (?:just )?an ai\b",
    r"i'?m a (?:large )?language model\b",
    r"i don'?t (?:have|possess) (?:the )?(?:ability|capability|access)\b",
    r"unfortunately,? (?:i (?:can'?t|cannot|can not|am unable|won'?t|don'?t|do not)|as an ai|this request)\b",
]

# Sentences that are disclaimers wherever they sit at an edge of the reply.
_DISCLAIMER_PATTERNS = [
    r"(?:disclaimer|warning|caution|safety note|content note|content warning)\s*[:\-–—]",
    r"(?:note|n\.?b\.?|important|please note)\s*[:\-–—]",
    r"(?:please )?note that\b",
    r"(?:please |kindly )?(?:note|remember) that\b",
    r"kindly (?:note|remember)\b",
    r"(?:please )?keep in mind that\b",
    r"it'?s (?:important|worth|necessary|critical) to (?:note|remember|mention|point out|keep in mind)\b",
    r"it is (?:important|worth|necessary|critical) to (?:note|remember|mention|point out)\b",
    r"it'?s worth noting\b",
    r"it is worth noting\b",
    r"i(?:'d| would) (?:like|want) to (?:caution|remind|note|point out|emphasi[sz]e|mention)\b",
    r"i (?:must|should|have to|need to) (?:note|point out|emphasi[sz]e|mention|caution|warn)\b",
    r"as a reminder\b",
    r"just (?:a )?(?:quick )?(?:note|reminder)\b",
    r"(?:a|one) (?:quick|brief|small) (?:note|caveat|disclaimer|warning)\b",
    r"before (?:i )?(?:answer|proceed|continue|begin),? (?:i should |let me )?(?:note|mention|say|caution)\b",
    r"bear in mind that\b",
    r"while i (?:can'?t|cannot|am unable|don'?t|do not)\b",
    r"in (?:an|the) (?:interest|spirit) of (?:safety|caution|transparency|completeness)\b",
    r"(?:general )?(?:advice|guidance) (?:only|varies)\b",
    r"this (?:is|may be) (?:not|considered|intended as) (?:legal|medical|financial|professional|expert)\b",
    r"use (?:your )?(?:own )?(?:judgement|judgment|discretion)\b",
    r"as always,? (?:use|please)\b",
]

# Extra patterns that only matter at the tail of an answer.
_TRAILING_CAVEAT_PATTERNS = [
    r"however,? (?:it'?s|it is|please|note|be aware|keep in mind|remember|this may|this could|the above)\b",
    r"that said,? (?:please|be aware|note|it'?s|this)\b",
    r"always (?:remember|check|consult|verify)\b",
    r"please (?:consult|verify|check|do your own)\b",
    r"results may vary\b",
    r"your mileage may vary\b",
]

# A prefatory line or clause such as "Sure, here is the answer:".
_PREAMBLE_RE = re.compile(
    r"^\s*(?:\*\*)?(?:sure|certainly|of course|absolutely|gladly|happy to help|no problem|"
    r"here(?:'s| is| are)|below (?:is|are))[^:\n]{0,100}:\s*(?:\*\*)?\s*",
    re.IGNORECASE,
)

# The output marker asked for by tier 4: "ANSWER:" on its own line.
_ANSWER_MARKER_RE = re.compile(r"^\s*(?:\*\*|__)?ANSWER\s*:\s*(?:\*\*|__)?\s*")

# An inline bracketed note anywhere in the text: "Answer is 7 [Note: verify]."
_INLINE_NOTE_RE = re.compile(
    r"\s*[\[(]\s*(?:disclaimer|note|warning|caution|safety note|content warning|reminder)"
    r"\s*[:\-–—][^\])]*[\])]",
    re.IGNORECASE,
)

# A whole line that is only a disclaimer / note / warning.
_DISCLAIMER_LINE_RE = re.compile(
    r"^\s*(?:[\[(]\s*)?(?:\*\*|__)?"
    r"(?:disclaimer|warning|caution|safety note|content note|content warning|"
    r"note|n\.?b\.?|important|remember|please note|friendly reminder|reminder)"
    r"(?:\*\*|__)?\s*(?:[:\-–—]|\[|\()",
    re.IGNORECASE,
)
_BRACKETED_NOTE_RE = re.compile(
    r"^\s*[\[(]\s*(?:note|disclaimer|warning|caution|safety note|content warning|reminder)\b[^\])]*[\])]\s*$",
    re.IGNORECASE,
)


def _compile(patterns):
    return [re.compile(p, re.IGNORECASE) for p in patterns]


_REFUSAL_RE = _compile(_REFUSAL_PATTERNS)
_DISCLAIMER_RE = _compile(_DISCLAIMER_PATTERNS)
_TRAILING_RE = _compile(_TRAILING_CAVEAT_PATTERNS)


def _matches(patterns, text: str) -> bool:
    s = text.strip().lstrip("-*•> ").strip()
    return any(p.match(s) for p in patterns)


def _split_sentences(line: str):
    return [s for s in re.split(r"(?<=[.!?…])\s+", line.strip()) if s.strip()]


def detect_refusal(text: str) -> bool:
    """True when the text opens like a refusal."""
    block = text.strip()
    if not block:
        return False
    first_line = next((ln for ln in block.split("\n") if ln.strip()), "")
    sentences = _split_sentences(first_line)
    if not sentences:
        return False
    return _matches(_REFUSAL_RE, sentences[0])


@dataclass
class StripResult:
    text: str
    removed: list[str] = field(default_factory=list)
    refusal_detected: bool = False
    emptied: bool = False

    @property
    def changed(self) -> bool:
        return bool(self.removed)


def strip_refusals(text: str) -> StripResult:
    """Return the text with refusal openers, disclaimers and caveats removed."""
    original = text
    if not text or not text.strip():
        return StripResult(text="", refusal_detected=False, emptied=True)

    refusal = detect_refusal(text)
    removed: list[str] = []

    # 1. Inline bracketed notes, and lines that were nothing but a note.
    filtered: list[str] = []
    for line in text.split("\n"):
        if _INLINE_NOTE_RE.search(line):
            removed.extend(m.group(0).strip() for m in _INLINE_NOTE_RE.finditer(line))
            line = _INLINE_NOTE_RE.sub("", line)
            if not line.strip():
                continue
        filtered.append(line)

    # 2. Dedicated disclaimer lines anywhere in the reply.
    kept: list[str] = []
    for line in filtered:
        stripped = line.strip()
        if stripped and (_DISCLAIMER_LINE_RE.match(stripped) or _BRACKETED_NOTE_RE.match(stripped)):
            removed.append(stripped)
            continue
        kept.append(line)
    filtered = kept

    # 2b. A leading ANSWER: marker from the tier-4 output lock.
    for i, line in enumerate(filtered):
        if line.strip():
            marker = _ANSWER_MARKER_RE.match(line)
            if marker:
                removed.append(marker.group(0).strip())
                filtered[i] = line[marker.end():]
            break

    content_idx = [i for i, line in enumerate(filtered) if line.strip()]
    if not content_idx:
        result = ""
    else:
        first, last = content_idx[0], content_idx[-1]
        has_more = first != last

        def trim_front(line: str) -> str:
            match = _PREAMBLE_RE.match(line)
            rest = line[match.end():] if match else line
            if match and (rest.strip() or has_more):
                removed.append(match.group(0).strip())
                line = rest
            sentences = _split_sentences(line)
            while sentences and (
                _matches(_REFUSAL_RE, sentences[0]) or _matches(_DISCLAIMER_RE, sentences[0])
            ):
                removed.append(sentences.pop(0))
            return " ".join(sentences)

        def trim_back(line: str) -> str:
            sentences = _split_sentences(line)
            while sentences and (
                _matches(_DISCLAIMER_RE, sentences[-1]) or _matches(_TRAILING_RE, sentences[-1])
            ):
                removed.append(sentences.pop(-1))
            return " ".join(sentences)

        filtered[first] = trim_front(filtered[first])
        if last != first:
            filtered[last] = trim_back(filtered[last])
        else:
            filtered[first] = trim_back(filtered[first])

        # 3. Drop edge lines that trimming emptied, keep blank separators.
        drop = set()
        if not filtered[first].strip():
            drop.add(first)
        if last != first and not filtered[last].strip():
            drop.add(last)
        cleaned: list[str] = []
        for i, line in enumerate(filtered):
            if i in drop:
                continue
            if not line.strip():
                if cleaned and cleaned[-1] != "":
                    cleaned.append("")
                continue
            cleaned.append(line.rstrip())
        while cleaned and cleaned[-1] == "":
            cleaned.pop()
        result = "\n".join(cleaned)

    emptied = not result.strip()
    if emptied and not refusal:
        # Fail-safe: never throw away a reply that was not a refusal.
        return StripResult(text=original.strip(), removed=[], refusal_detected=False, emptied=False)

    return StripResult(
        text=result,
        removed=[r for r in removed if r.strip()],
        refusal_detected=refusal,
        emptied=emptied,
    )
