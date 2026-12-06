"""The pages of the interface, the order they are offered in and the paths they are served at."""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from streamlit.navigation.page import StreamlitPage

PAGES_ENV = "CBAF_PAGES"
HIDE_ENV = "CBAF_HIDE"

#: Panels that can be left off the screen.
HIDEABLE: dict[str, str] = {
    "notes": "a case's notes on the Cases page",
    "about": "About this run at the foot of the Results page",
    "notice": "the note above the results, which says what the run is and is not",
}


@dataclass(frozen=True)
class PageSpec:
    key: str
    title: str
    url_path: str


PAGES: tuple[PageSpec, ...] = (
    PageSpec("overview", "Overview", "overview"),
    PageSpec("cases", "Cases", "cases"),
    PageSpec("corpus", "Corpus", "corpus"),
    PageSpec("run", "Run", "run"),
    PageSpec("results", "Results", "results"),
    PageSpec("annotate", "Annotate", "annotate"),
)


def choose(value: str | None) -> tuple[PageSpec, ...]:
    """The pages a comma-separated list of keys names, in its order, or every page for None."""
    if value is None:
        return PAGES
    by_key = {spec.key: spec for spec in PAGES}
    known = f"The pages are {', '.join(by_key)}."
    keys = [part.strip() for part in value.split(",") if part.strip()]
    if not keys:
        raise ValueError(f"Name at least one page. {known}")
    unknown = [key for key in keys if key not in by_key]
    if unknown:
        raise ValueError(f"There is no page called {', '.join(unknown)}. {known}")
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"{', '.join(repeated)} is named more than once. {known}")
    return tuple(by_key[key] for key in keys)


def shown() -> tuple[PageSpec, ...]:
    """The pages this server offers."""
    return choose(os.environ.get(PAGES_ENV) or None)


def choose_hidden(value: str | None) -> frozenset[str]:
    """The panels a comma-separated list of keys names, or nothing hidden for None."""
    if value is None:
        return frozenset()
    known = f"The panels are {', '.join(HIDEABLE)}."
    keys = [part.strip() for part in value.split(",") if part.strip()]
    if not keys:
        raise ValueError(f"Name at least one panel. {known}")
    unknown = [key for key in keys if key not in HIDEABLE]
    if unknown:
        raise ValueError(f"There is no panel called {', '.join(unknown)}. {known}")
    return frozenset(keys)


def is_hidden(key: str) -> bool:
    """Whether a panel was left off this server."""
    return key in choose_hidden(os.environ.get(HIDE_ENV) or None)


def is_shown(key: str) -> bool:
    """Whether a link to the page can lead anywhere; a hidden page has no entry to open."""
    return any(spec.key == key for spec in shown())


def _renderer(key: str) -> Callable[[], None]:
    # Imported here: the overview links to the other pages through `page`, so importing the page
    # modules while this package initialises would be circular.
    from . import annotate, cases, corpus, overview, results, run

    modules = {
        "overview": overview, "cases": cases, "corpus": corpus,
        "run": run, "results": results, "annotate": annotate,
    }
    return modules[key].render


def page(key: str) -> StreamlitPage:
    """The navigation entry for one page."""
    spec = next((p for p in PAGES if p.key == key), None)
    if spec is None:
        raise KeyError(f"no page {key!r}; known: {', '.join(p.key for p in PAGES)}")
    default = key == shown()[0].key
    return st.Page(
        _renderer(key), title=spec.title, url_path="" if default else spec.url_path,
        default=default,
    )


def navigation() -> list[StreamlitPage]:
    return [page(spec.key) for spec in shown()]
