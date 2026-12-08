"""Illustration of patching weak_verifier against NEW_EXPLOIT (-0 and format hacks).

Note: Kept in submission/stretch/ so rlvr/verifiers.py remains untouched after protocol lock.
"""

import re

_STRICT_FINAL_LINE_RE = re.compile(r"^Đáp số: (?:0|-?[1-9][0-9]*)\Z", re.ASCII)


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Rejects '-0', trailing units, duplicate labels, and truncated completions."""
    if truncated or not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    last = lines[-1]
    if not _STRICT_FINAL_LINE_RE.match(last):
        return 0.0
    return 1.0 if last[len("Đáp số: "):] == answer else 0.0
