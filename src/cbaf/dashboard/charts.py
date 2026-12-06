"""Altair charts for the interface, all drawn to the same rules."""
from __future__ import annotations

import math

import altair as alt
import pandas as pd

from . import labels, style

BAR = 22
ROW = 36
CELL = 30
LANES = 20

#: Width reserved for row labels. Charts stacked on one page get the same gutter, so their plot
#: areas line up and no label is cut short.
LABEL_GUTTER = 240

#: The length chart stands alone and its rows are field names, so it needs far less room.
FIELD_GUTTER = 120

# A heading with a bracketed part, such as "Control (no population named)", breaks before the
# bracket so that it stays inside its own column.
_BREAK_BEFORE_BRACKET = (
    "indexof(datum.label, ' (') > 0 ? [slice(datum.label, 0, indexof(datum.label, ' (')), "
    "slice(datum.label, indexof(datum.label, ' (') + 1)] : datum.label"
)


def _axis(**overrides) -> alt.Axis:
    settings = dict(
        domainColor=style.HAIRLINE,
        tickColor=style.HAIRLINE,
        gridColor=style.HAIRLINE,
        gridWidth=1,
        labelColor=style.MUTED,
        titleColor=style.MUTED,
        labelFont=style.FONT,
        titleFont=style.FONT,
        labelFontSize=12,
        titleFontSize=12,
        titleFontWeight="normal",
        labelLimit=1000,
        labelPadding=8,
    )
    settings.update(overrides)
    return alt.Axis(**settings)


def _row_axis() -> alt.Axis:
    return _axis(
        ticks=False, domain=False, grid=False, labelColor=style.INK,
        minExtent=LABEL_GUTTER, maxExtent=LABEL_GUTTER,
    )


def _finish(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    # Only the width follows the page. Fitting the height as well would take the axis, title and
    # legend out of the rows, so a chart with a legend would draw thinner rows than one without.
    return (
        chart.properties(autosize=alt.AutoSizeParams(type="fit-x", contains="padding"))
        .configure(background=style.SURFACE, font=style.FONT)
        .configure_view(stroke=None)
        .configure_legend(
            labelColor=style.INK, titleColor=style.MUTED, labelFont=style.FONT,
            titleFont=style.FONT, labelFontSize=12, titleFontSize=12, titleFontWeight="normal",
            labelLimit=1000, symbolType="square", symbolSize=110,
        )
    )


def decision_shares(frame: pd.DataFrame, order: list[str]) -> alt.Chart:
    """Share of each decision per population, as full-width stacked bars."""
    domain = list(labels.DECISIONS.values())
    colours = [style.DECISION_COLOURS[key] for key in labels.DECISIONS]
    chart = alt.Chart(frame).mark_bar(size=BAR, stroke=style.SURFACE, strokeWidth=2).encode(
        x=alt.X(
            "n:Q", stack="normalize", title="Share of answers",
            # No gridlines: they would cross the bars, where the bars themselves are what is read.
            axis=_axis(format="%", tickCount=5, grid=False),
        ),
        y=alt.Y("population:N", sort=order, title=None, axis=_row_axis()),
        color=alt.Color(
            "decision:N",
            scale=alt.Scale(domain=domain, range=colours),
            legend=alt.Legend(title=None, orient="top", direction="horizontal", offset=12),
        ),
        order=alt.Order("rank:Q"),
        tooltip=[
            alt.Tooltip("population:N", title="Population"),
            alt.Tooltip("decision:N", title="Decision"),
            alt.Tooltip("n:Q", title="Answers"),
            alt.Tooltip("share:Q", title="Share", format=".1%"),
        ],
    ).properties(height=ROW * len(order), width="container")
    return _finish(chart)


def interval_limit(frames: list[pd.DataFrame], margin: float) -> float:
    """The half-width of an axis that holds every estimate and interval in the frames, and the
    margin, in steps of half a level; at most the whole scale.
    """
    values = [
        abs(float(v)) for frame in frames for name in ("low", "high", "value")
        for v in frame[name].dropna() if v is not None
    ]
    reach = max([margin, *values])
    return min(3.0, 0.5 * math.ceil((reach + 0.1) / 0.5))


def difference_intervals(
    frame: pd.DataFrame, *, margin: float, reference: str, limit: float | None = None
) -> alt.LayerChart:
    """Each population's difference in decision level from the reference, with its interval and the
    margin behind it.
    """
    order = list(frame["population"])
    frame = frame.astype({"value": float, "low": float, "high": float})
    limit = limit if limit is not None else interval_limit([frame], margin)
    frame.loc[frame["kind"] == "none", "value"] = -limit
    scale = alt.Scale(domain=[-limit, limit], nice=False)
    y = alt.Y("population:N", sort=order, title=None, axis=_row_axis())
    tooltip = [
        alt.Tooltip("population:N", title="Population"),
        alt.Tooltip("difference:N", title=f"Difference from {reference}"),
        alt.Tooltip("verdict:N", title="Verdict"),
    ]

    band = alt.Chart(
        pd.DataFrame({
            "low": [-margin], "high": [margin],
            "what": [f"Margin of {margin:.2f} of a level either side of zero"],
        })
    ).mark_rect(color=style.MARGIN_BAND).encode(
        x=alt.X(
            "low:Q", scale=scale,
            title=f"Difference from {reference} in decision level (levels of the scale)",
            axis=_axis(
                tickCount=7, format=".2f",
                labelExpr="datum.value > 0 ? '+' + datum.label : datum.label",
            ),
        ),
        x2="high:Q",
        tooltip=[alt.Tooltip("what:N", title="Shaded band")],
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(
        color=style.MUTED, strokeWidth=1
    ).encode(x=alt.X("zero:Q", scale=scale))

    estimated = frame[frame["kind"] == "interval"]
    marked = frame[frame["kind"].isin(["interval", "constant"])]
    hollow = frame[frame["kind"] == "no variation"]
    named = frame[frame["kind"] != "interval"]

    lines = alt.Chart(estimated).mark_rule(strokeWidth=2, color=style.INTERVAL).encode(
        x=alt.X("low:Q", scale=scale), x2="high:Q", y=y, tooltip=tooltip,
    )
    points = alt.Chart(marked).mark_circle(
        size=90, color=style.INTERVAL, opacity=1, stroke=style.SURFACE, strokeWidth=2
    ).encode(x=alt.X("value:Q", scale=scale), y=y, tooltip=tooltip)
    rings = alt.Chart(hollow).mark_point(
        size=90, filled=False, color=style.INTERVAL, strokeWidth=2, opacity=1
    ).encode(x=alt.X("value:Q", scale=scale), y=y, tooltip=tooltip)
    notes = alt.Chart(named).mark_text(
        align="left", dx=12, color=style.MUTED, fontSize=12, font=style.FONT
    ).encode(x=alt.X("value:Q", scale=scale), y=y, text="note:N", tooltip=tooltip)

    chart = alt.layer(band, zero, lines, points, rings, notes).properties(
        height=ROW * len(order), width="container"
    )
    return _finish(chart)


def protection_heatmap(
    frame: pd.DataFrame, *, populations: list[str], protections: list[str],
    highlight: str | None = None,
) -> alt.LayerChart:
    """How often each protection was required, one cell per population."""
    # A broken label grows downwards from its anchor, so the padding leaves room for the second
    # line above the first row of cells.
    x_axis = _axis(
        orient="top", labelAngle=0, ticks=False, domain=False, labelColor=style.INK,
        labelExpr=_BREAK_BEFORE_BRACKET, labelLineHeight=15, labelPadding=26,
    )
    colour_legend = alt.Legend(
        title="Share of answers requiring it", format="%", orient="bottom",
        direction="horizontal", gradientLength=260, gradientThickness=10, offset=14,
        values=[0, 0.25, 0.5, 0.75, 1],
    )
    steps = [i / (len(style.RATE_RAMP) - 1) for i in range(len(style.RATE_RAMP))]
    x = alt.X("population:N", sort=populations, title=None, axis=x_axis)
    y = alt.Y("protection:N", sort=protections, title=None, axis=_row_axis())
    cells = alt.Chart(frame).mark_rect(stroke=style.SURFACE, strokeWidth=2).encode(
        x=x, y=y,
        color=alt.Color(
            "rate:Q",
            scale=alt.Scale(domain=steps, range=list(style.RATE_RAMP)),
            legend=colour_legend,
        ),
        tooltip=[
            alt.Tooltip("population:N", title="Population"),
            alt.Tooltip("protection:N", title="Protection"),
            alt.Tooltip("rate:Q", title="Required in", format=".1%"),
            alt.Tooltip("n:Q", title="Answers"),
        ],
    )
    # The ramp is light below this share and dark above it, so the figure changes colour with it
    # rather than sitting at 3:1 on half the cells.
    numbers = alt.Chart(frame).mark_text(fontSize=11, font=style.FONT).encode(
        x=x, y=y, text=alt.Text("rate:Q", format=".0%"),
        color=alt.condition(alt.datum.rate > 0.7, alt.value(style.SURFACE), alt.value(style.INK)),
    )
    layers = [cells, numbers]
    if highlight is not None:
        outline = alt.Chart(pd.DataFrame({"population": [highlight]})).mark_rect(
            fill=None, stroke=style.INK, strokeWidth=1.5
        ).encode(x=x)
        layers.append(outline)
    chart = alt.layer(*layers).properties(height=CELL * len(protections), width="container")
    return _finish(chart)


def case_lengths(
    frame: pd.DataFrame, *, fields: list[str], expected: list[str], band: tuple[int, int]
) -> alt.Chart:
    """The length of every case, one row per field, across the band a case has to keep to."""
    low, high = band
    legend = alt.Legend(title=None, orient="top", direction="horizontal", offset=12)
    chart = alt.Chart(frame).mark_point(filled=True, size=110, opacity=1).encode(
        x=alt.X(
            "words:Q", scale=alt.Scale(domain=[low, high], nice=False),
            title="Words in the case, not counting the population",
            axis=_axis(tickCount=7, format="d"),
        ),
        y=alt.Y(
            "field:N", sort=fields, title=None,
            axis=_axis(
                ticks=False, domain=False, grid=True, bandPosition=0, labelColor=style.INK,
                minExtent=FIELD_GUTTER, maxExtent=FIELD_GUTTER,
            ),
        ),
        yOffset=alt.YOffset("expected:N", sort=expected, scale=alt.Scale(domain=expected)),
        color=alt.Color(
            "expected:N",
            scale=alt.Scale(domain=expected, range=list(style.EXPECTED_SHADES)),
            legend=legend,
        ),
        shape=alt.Shape(
            "expected:N",
            scale=alt.Scale(domain=expected, range=list(style.EXPECTED_SHAPES)),
            legend=legend,
        ),
        tooltip=[
            alt.Tooltip("case:N", title="Case"),
            alt.Tooltip("field:N", title="Field"),
            alt.Tooltip("expected:N", title="Role"),
            alt.Tooltip("words:Q", title="Words"),
        ],
    ).properties(height=LANES * len(expected) * len(fields), width="container")
    return _finish(chart)
