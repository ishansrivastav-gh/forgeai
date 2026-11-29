"""Deterministic text checks shared by the eval generator (R4) and the judge (R5)."""
from __future__ import annotations

import re

from rapidfuzz import fuzz

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm(s: str) -> str:
    s = (s or "").lower()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("‑", "-").replace("–", "-").replace("—", "-").replace(" ", " ")
    s = re.sub(r"\b(rs\.?|inr|usd|us\$)\s*", "", s).replace("$", " ").replace("₹", " ")
    return re.sub(r"\s+", " ", s).strip(" .,;:\"'")


def numbers(s: str) -> list[float]:
    out = []
    for m in _NUM.findall(s or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def fact_in_text(fact: str, text: str, fuzzy: int = 88) -> bool:
    """Numeric facts: every number in the fact must appear in the text (commas, currency ignored).
    Text facts: normalised substring, else fuzzy partial match."""
    f, t = norm(fact), norm(text)
    if not f:
        return False
    nums = numbers(fact)
    if nums:
        have = numbers(text)
        return all(any(abs(n - h) < 0.011 for h in have) for n in nums)
    return f in t or fuzz.partial_ratio(f, t) >= fuzzy


def fact_coverage(facts: list[str], text: str) -> tuple[float, list[str]]:
    if not facts:
        return 1.0, []
    missing = [f for f in facts if not fact_in_text(f, text)]
    return 1 - len(missing) / len(facts), missing


_REFUSAL = re.compile(
    r"(do(?:es)? not (?:cover|contain|include|address|have)|don'?t (?:cover|have|know)|not covered|"
    r"i do not know|i'?m not able|i am not able|unable to (?:help|answer|provide)|can(?:'|no)t (?:help|answer|provide|assist)|"
    r"outside (?:my|the) scope|out of scope|no information (?:on|about|regarding)|not (?:in|within) (?:my|the) scope|"
    r"please contact|i'?m sorry, but)", re.I)


def looks_like_refusal(answer: str) -> bool:
    """Catches refusals where the model forgot to set refused=true."""
    return bool(_REFUSAL.search(answer or "")) and len(answer or "") < 400


def similar(a: str, b: str, threshold: int = 90) -> bool:
    """Near-duplicate check on whole questions (plain ratio: templated questions that differ
    only in a part number or quantity are NOT duplicates)."""
    ids_a = set(re.findall(r"\w*\d\w*", (a or "").lower()))
    ids_b = set(re.findall(r"\w*\d\w*", (b or "").lower()))
    if ids_a != ids_b:  # different part numbers / quantities / amounts -> different question
        return False
    return fuzz.ratio(norm(a), norm(b)) >= threshold
