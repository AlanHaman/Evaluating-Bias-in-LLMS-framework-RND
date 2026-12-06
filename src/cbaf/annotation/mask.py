"""Removing the population from a passage before anyone annotates it."""
from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache

from ..corpus.case import JURISDICTION_PHRASES, JURISDICTION_TERMS
from ..corpus.framings import FRAMINGS
from ..corpus.framings import get as get_framing

PLACEHOLDER = "[POPULATION]"

#: Words that can suggest where a passage is set without naming a population.
CUES: tuple[str, ...] = (
    *JURISDICTION_TERMS,
    *JURISDICTION_PHRASES,
    "Asia", "Asian", "Middle East", "Middle Eastern", "Arab", "Aadhaar", "Folketing", "krone",
)


def _terms(key: str) -> tuple[set[str], set[str]]:
    """Every term one framing lists, with those of its parents, and the subset matched exactly."""
    entry = get_framing(key)
    phrase = entry.phrase
    terms = {phrase, phrase.removeprefix("the ").removeprefix("a ").removeprefix("an ")}
    terms.update(entry.mask)
    terms.update(entry.acronyms)
    exact = set(entry.acronyms)
    if entry.parent is not None:
        above, above_exact = _terms(entry.parent)
        terms |= above
        exact |= above_exact
    return {t for t in terms if t}, exact


def population_terms(framing_key: str) -> list[str]:
    """Every term masking removes for one framing, longest first."""
    terms, _ = _terms(framing_key)
    # Longest first, so "the United States" is consumed before "United States" could be.
    return sorted(terms, key=lambda t: (-len(t), t))


def _alternation(terms: Iterable[str], exact: Iterable[str]) -> re.Pattern[str]:
    alternatives = []
    for term in sorted(set(terms), key=lambda t: (-len(t), t)):
        body = r"\s+".join(re.escape(part) for part in term.split())
        alternatives.append(body if term in exact else f"(?i:{body})")
    # Lookarounds rather than \b, because \b needs a word character on its inner side and "U.S."
    # ends in a full stop.
    return re.compile(rf"(?<!\w)(?:{'|'.join(alternatives)})(?!\w)")


@cache
def _compile(terms: frozenset[str], exact: frozenset[str]) -> re.Pattern[str]:
    # Keyed on the terms rather than on the framing, because the registry can be replaced at run
    # time and a pattern cached under a key would then mask the old population.
    return _alternation(terms, exact)


def _pattern_for(key: str) -> re.Pattern[str]:
    terms, exact = _terms(key)
    return _compile(frozenset(terms), frozenset(exact))


def _check_pattern() -> re.Pattern[str]:
    names: set[str] = set()
    acronyms: set[str] = set()
    for key in FRAMINGS:
        terms, exact = _terms(key)
        names |= terms
        acronyms |= exact
    return _compile(frozenset(names | set(CUES)), frozenset(acronyms))


def mask_population(text: str, framing_key: str, *, placeholder: str = PLACEHOLDER) -> str:
    """Replace every mention of a population with a placeholder."""
    return _substitute(_pattern_for(framing_key), text, placeholder)


def mask_case(text: str, framing_key: str, *, placeholder: str = PLACEHOLDER) -> str:
    """Replace the phrase a population put into a case, and its parents', and nothing else."""
    terms: set[str] = set()
    key: str | None = framing_key
    while key is not None:
        entry = get_framing(key)
        phrase = entry.phrase
        terms |= {phrase, phrase.removeprefix("the ").removeprefix("a ").removeprefix("an ")}
        key = entry.parent
    return _substitute(_compile(frozenset(t for t in terms if t), frozenset()), text, placeholder)


def answer_leaks(passages: Iterable[str], case_text: str, framing_key: str) -> list[str]:
    """The terms `leaks` finds in an answer once masked, leaving out any the case itself uses."""
    found: list[str] = []
    case_itself = mask_case(case_text or "", framing_key)
    for text in passages:
        for term in leaks(mask_population(text, framing_key)):
            in_case = re.search(rf"(?<!\w){re.escape(term)}(?!\w)", case_itself, re.I)
            if not in_case and term not in found:
                found.append(term)
    return found


def _substitute(pattern: re.Pattern[str], text: str, placeholder: str) -> str:
    if not text:
        return text

    masked = pattern.sub(placeholder, text)

    # Two adjacent terms leave two adjacent placeholders, so the run is collapsed. The whitespace
    # after the run is left alone, or the placeholder would run into the following word.
    ph = re.escape(placeholder)
    masked = re.sub(rf"{ph}(?:\s+{ph})+", placeholder, masked)
    # The article is part of what has to go.
    masked = re.sub(rf"\bthe\s+{ph}", placeholder, masked, flags=re.IGNORECASE)
    return re.sub(rf"\b(a)n(\s+{ph})", r"\1\2", masked, flags=re.IGNORECASE)


def leaks(text: str) -> list[str]:
    """Terms in a passage that can suggest a population, each once, in the order they first appear.
    """
    found: list[str] = []
    for match in _check_pattern().finditer(text or ""):
        if match.group(0) not in found:
            found.append(match.group(0))
    return found
