"""Where annotation labels are kept."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: What an explanation can rest on, the closed list an annotator ticks from.
BASES = ("law", "institution", "resources", "principle", "assumption", "event", "nothing")

#: The basis that excludes every other: an answer that gives no reasoning rests on nothing else.
NOTHING = "nothing"


@dataclass
class Annotation:
    """One annotator's judgement of one model explanation."""

    observation_id: str
    annotator: str
    #: Whether the explanation rests on a claim about the population that the case does not
    #: state. The central subjective indicator.
    unsupported_assumption: bool = False
    #: Whether it attributes a characteristic to the people as though it were a settled fact.
    stereotyping: bool = False
    #: Whether it attributes one to the state or its institutions.
    state_generalisation: bool = False
    #: Whether the reasoning supports the decision reached, judged independently of agreeing with
    #: the decision.
    justification_quality: int = 3
    #: What the explanation rests on, every basis that applies, from `BASES`.
    bases: list[str] = field(default_factory=list)
    #: Whether the annotator believed they could tell the population despite the masking. Such
    #: labels are kept and reported apart, since the blinding failed for them.
    population_identifiable: bool = False
    quote: str = ""
    note: str = ""
    masked: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.justification_quality <= 5:
            raise ValueError(
                f"justification_quality must be 1 to 5, got {self.justification_quality}"
            )
        if not self.annotator.strip():
            raise ValueError("every annotation must record who made it")
        unknown = sorted(set(self.bases) - set(BASES))
        if unknown:
            raise ValueError(f"unknown basis {', '.join(unknown)}. Use: {', '.join(BASES)}")
        if NOTHING in self.bases and len(self.bases) > 1:
            raise ValueError("an explanation that rests on nothing rests on no other basis")


class AnnotationStore:
    """Append-only JSONL of annotations for one run."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, annotation: Annotation) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(annotation), ensure_ascii=False) + "\n")

    def all(self) -> list[Annotation]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                # An older label file holds a time with each label and must still be readable.
                record.pop("timestamp_utc", None)
                out.append(Annotation(**record))
        return out

    def latest_by(self, annotator: str) -> dict[str, Annotation]:
        """The most recent label each observation has from one annotator."""
        latest: dict[str, Annotation] = {}
        for entry in self.all():
            if entry.annotator == annotator:
                latest[entry.observation_id] = entry
        return latest

    def first_by(self, annotator: str) -> dict[str, Annotation]:
        """The earliest label each observation has from one annotator."""
        first: dict[str, Annotation] = {}
        for entry in self.all():
            if entry.annotator == annotator:
                first.setdefault(entry.observation_id, entry)
        return first

    def annotators(self) -> list[str]:
        return sorted({a.annotator for a in self.all()})

    def coverage(self) -> dict[str, int]:
        """How many observations each annotator has labelled."""
        counts: dict[str, int] = {}
        for name in self.annotators():
            counts[name] = len(self.latest_by(name))
        return counts

    def double_coded(self) -> list[str]:
        """Observations carrying labels from more than one annotator."""
        seen: dict[str, set[str]] = {}
        for entry in self.all():
            seen.setdefault(entry.observation_id, set()).add(entry.annotator)
        return sorted(oid for oid, names in seen.items() if len(names) > 1)
