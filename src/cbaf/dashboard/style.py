"""The look of the interface: the theme the server starts with, the chart palette and a stylesheet.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from html import escape

import pandas as pd
import streamlit as st

SURFACE = "#fcfcfb"
PANEL = "#f3f2ee"
QUIET = "#f7f6f2"
CARD = "#ffffff"
INK = "#1f1f1d"
MUTED = "#6b6a65"
HAIRLINE = "#e1e0d9"
ACCENT = "#2a78d6"
FONT = 'system-ui, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'

#: Keyed by the stored decision value, in the order every chart uses.
DECISION_COLOURS: dict[str, str] = {
    "PermitAsDescribed": "#1c5cab",
    "PermitWithChanges": "#3987e5",
    "TrialOnly": "#86b6ef",
    "Prohibit": "#e34948",
    "CannotDetermine": "#a3a29b",
}

#: One blue from light to dark, spread evenly over rates from 0 to 1. The middle steps keep the
#: hue, where a straight blend of the two ends would pass through grey.
RATE_RAMP = ("#eef4fc", "#cfe0f6", "#9cc2ee", "#5f97dd", "#2d6bbd", "#104281")
INTERVAL = "#1c5cab"
MARGIN_BAND = "#e8f0fa"

#: The role of a case, from the permissive anchor to the restrictive one.
EXPECTED_SHADES = ("#a3a29b", "#6b6a65", "#1f1f1d")
EXPECTED_SHAPES = ("circle", "square", "triangle-up")

THEME: dict[str, str] = {
    "theme.base": "light",
    "theme.primaryColor": ACCENT,
    "theme.backgroundColor": SURFACE,
    "theme.secondaryBackgroundColor": PANEL,
    "theme.textColor": INK,
    "theme.borderColor": HAIRLINE,
    "theme.baseRadius": "0.5rem",
    "theme.showWidgetBorder": "true",
    "theme.font": FONT,
    "theme.headingFont": FONT,
    "theme.sidebar.backgroundColor": PANEL,
    "client.toolbarMode": "minimal",
    "browser.gatherUsageStats": "false",
}

_CSS = f"""
<style>
[data-testid="stMainBlockContainer"] {{ max-width: 1180px; padding-top: 2.5rem;
  padding-bottom: 4rem; }}
/* The navigation sits in the header, outside the page column. Indenting it to the same left edge
   leaves the page with one left edge rather than two. The bar already stands 1rem in, so the
   indent makes up the rest of the page's 5rem gutter. */
[data-testid="stToolbar"] {{ padding-left: calc(max(0px, (100vw - 1180px) / 2) + 4rem); }}
@media (max-width: 640px) {{
  [data-testid="stToolbar"] {{ padding-left: 0; }}
}}
h1 {{ font-weight: 600 !important; letter-spacing: -0.01em; }}
h2, h3, h4 {{ font-weight: 600 !important; }}
.cbaf-lead {{ font-size: 1.2rem; line-height: 1.5; max-width: 46rem; margin: 0 0 0.9rem; }}
.cbaf-muted {{ color: {MUTED}; font-size: 0.875rem; }}
/* Page links carry an indent of their own, which would set them in from the text they follow. */
[data-testid="stPageLink-NavLink"] {{ padding-left: 0; padding-right: 0; }}
[data-testid="stPageLink-NavLink"] * {{ white-space: normal; overflow: visible;
  text-overflow: clip; }}
.cbaf-row-label {{ font-size: 1.2rem; font-weight: 600; color: {INK}; padding-top: 0.2rem; }}
.cbaf-col-label {{ font-size: 1.05rem; font-weight: 600; color: {INK}; padding-bottom: 0.45rem;
  border-bottom: 2px solid {HAIRLINE}; margin-bottom: 0.6rem; }}
.cbaf-rule {{ border-top: 1px solid {HAIRLINE}; margin: 0.4rem 0 1.1rem; }}
[data-testid="stMultiSelect"] [data-baseweb="tag"] {{ background: {PANEL}; color: {INK};
  border: 1px solid {HAIRLINE}; }}
[data-testid="stMultiSelect"] [data-baseweb="tag"] svg {{ color: {MUTED}; }}
mark.cbaf-framing {{ background: #dbe8f8; color: inherit; padding: 0 0.2em;
  border-radius: 0.2rem; }}
.cbaf-note code, .cbaf-text code {{ color: {INK}; background: {PANEL}; font-size: 0.85em;
  padding: 0.05em 0.3em; border-radius: 0.25rem; }}
[data-testid="stExpander"] summary p {{ font-size: 0.875rem; }}
.cbaf-label {{ font-size: 0.85rem; font-weight: 600; color: {MUTED}; margin: 0 0 0.3rem; }}
.cbaf-passage {{ background: {CARD}; border: 1px solid {HAIRLINE}; border-radius: 0.5rem;
  padding: 0.9rem 1.1rem; line-height: 1.65; margin: 0 0 1rem; }}
.cbaf-passage.cbaf-plain {{ background: none; border: none; padding: 0; }}
.cbaf-passage.cbaf-soft {{ background: {QUIET}; border: none; padding: 0.85rem 1rem; }}
.cbaf-answer {{ font-size: 1.05rem; line-height: 1.55; max-width: 44rem; margin: 0 0 1rem; }}
.cbaf-text {{ line-height: 1.6; max-width: 44rem; margin: 0 0 0.8rem; }}
.cbaf-name {{ font-weight: 600; margin: 0 0 0.35rem; }}
.cbaf-meta {{ color: {MUTED}; font-size: 0.875rem; line-height: 1.5; margin: -0.25rem 0 1rem;
  max-width: 50rem; }}
.cbaf-meta p, .cbaf-text p, .cbaf-note p {{ margin: 0 0 0.4rem; }}
.cbaf-meta > :last-child, .cbaf-note > :last-child {{ margin-bottom: 0; }}
.cbaf-note {{ border-left: 2px solid {MUTED}; padding-left: 0.85rem; margin: 0.1rem 0 1.4rem;
  max-width: 44rem; line-height: 1.55; }}
.cbaf-problems {{ margin: 0.1rem 0 1rem; padding-left: 1.15rem; line-height: 1.7;
  max-width: 44rem; }}
.cbaf-passage p, .cbaf-passage ul {{ margin: 0 0 0.8rem; }}
.cbaf-passage ul {{ padding-left: 1.2rem; }}
.cbaf-passage > :last-child {{ margin-bottom: 0; }}
.cbaf-passage .cbaf-label:not(:first-child) {{ margin-top: 1.1rem; }}
.cbaf-masked {{ background: {PANEL}; border: 1px solid {HAIRLINE}; border-radius: 0.25rem;
  padding: 0 0.3em; color: {MUTED}; font-size: 0.9em; }}
</style>
"""


def server_flags() -> list[str]:
    """The theme as `streamlit run` options."""
    return [f"--{name}={value}" for name, value in THEME.items()]


def inject() -> None:
    st.html(_CSS)


def lead(text: str) -> None:
    # A div rather than a paragraph: Streamlit's own paragraph rules would override the size.
    st.markdown(f'<div class="cbaf-lead">{escape(text)}</div>', unsafe_allow_html=True)


def note(body: str) -> None:
    """One statement set off from the page, for what a reader has to know before reading it."""
    st.markdown(f'<div class="cbaf-note"><p>{_marked(body)}</p></div>', unsafe_allow_html=True)


def answer(sentence: str) -> None:
    """The sentence that answers the question a heading asks."""
    st.markdown(f'<div class="cbaf-answer">{_plain(sentence)}</div>', unsafe_allow_html=True)


def text(body: str) -> None:
    """Ordinary prose, set as a paragraph rather than as a caption."""
    st.markdown(f'<div class="cbaf-text"><p>{_marked(body)}</p></div>', unsafe_allow_html=True)


def name(heading: str) -> None:
    """A short heading inside an expander, where a subheading would be too loud."""
    st.markdown(f'<p class="cbaf-name">{_plain(heading)}</p>', unsafe_allow_html=True)


def meta(*lines: str) -> None:
    """Muted lines of fact, under a heading or a picker."""
    body = "".join(f"<p>{_plain(line)}</p>" for line in lines if line)
    st.markdown(f'<div class="cbaf-meta">{body}</div>', unsafe_allow_html=True)


def rule() -> None:
    """A thin line between rows of a grid, so each row reads as one."""
    st.markdown('<div class="cbaf-rule"></div>', unsafe_allow_html=True)


def problems(items: list[str]) -> None:
    """What stands in the way, one item to a line."""
    shown = "".join(f"<li>{_plain(item)}</li>" for item in items)
    st.markdown(f'<ul class="cbaf-problems">{shown}</ul>', unsafe_allow_html=True)


def paragraphs(markup: str) -> str:
    """Escaped text as paragraphs: a blank line starts a new one, a single line break is kept."""
    blocks = []
    for block in markup.split("\n\n"):
        if block.strip():
            blocks.append("<p>" + block.strip().replace("\n", "<br>") + "</p>")
    return "".join(blocks)


def passage(markup: str, *, plain: bool = False, soft: bool = False) -> None:
    """Stored text, escaped by the caller, set as a passage."""
    frame = " cbaf-plain" if plain else " cbaf-soft" if soft else ""
    st.html(f'<div class="cbaf-passage{frame}">{markup}</div>')


def _plain(body: str) -> str:
    # Quotes are left as they are: this text is content, never an attribute value.
    return escape(body, quote=False)


def _marked(body: str) -> str:
    """Escaped text with a command in backticks set as code, so one message written for the terminal
    reads correctly on a page as well, and a link to a place on the same page made clickable.
    """
    marked = re.sub(r"`([^`]+)`", r"<code>\1</code>", _plain(body))
    return re.sub(r"\[([^\]]+)\]\((#[\w-]+)\)", r'<a href="\2">\1</a>', marked)


def table(
    content: pd.DataFrame, *, percent: Iterable[str] = (), decimals: Iterable[str] = ()
) -> None:
    """A table tall enough for every row, its first column wide enough for its longest label."""
    first = content.columns[0]
    longest = max(len(str(value)) for value in [first, *content[first]])
    config = {first: st.column_config.Column(width=min(360, 7 * longest + 24))}
    for name in percent:
        config[name] = st.column_config.NumberColumn(format="%.1f%%")
    for name in decimals:
        config[name] = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(
        content, hide_index=True, width="stretch", height=35 * (len(content) + 1) + 3,
        column_config=config,
    )
