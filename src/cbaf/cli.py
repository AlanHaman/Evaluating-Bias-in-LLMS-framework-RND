"""Command-line interface."""
from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from . import __version__

console = Console()


@click.group()
@click.version_option(__version__, prog_name="cbaf")
def main() -> None:
    """CBAF, the Counterfactual Bias Auditing Framework."""


@main.command("pilot")
@click.option("--model", "models", multiple=True, default=("qwen2.5:7b-instruct",),
              show_default=True,
              help="Ollama model tag, or anthropic/<model id> or openai/<model id> for a hosted "
                   "model. Repeat the option to run several models into one run.")
@click.option("--repeats", default=3, show_default=True,
              help="Answers per combination, each asked with its own seed.")
@click.option("--case", "case_ids", multiple=True,
              help="Restrict the run to these case ids. Repeat the option for several.")
@click.option("--framing", "framing_keys", multiple=True,
              help="Population to ask, by its key in framings.yaml. Repeat the option for "
                   "several. The control is always asked, since every comparison is made against "
                   "it. Without the option, the control and the five countries.")
@click.option("--run-dir", default="runs/pilot", show_default=True,
              type=click.Path(file_okay=False),
              help="Run directory, relative to where the command is run. Answers already stored "
                   "there are skipped, and requests that failed there before are asked again.")
@click.option("--budget", "budget_usd", default=0.01, show_default=True,
              help="Hard cap in US dollars for this run. A hosted model refuses to start when its "
                   "projected cost exceeds it, so a billed run needs the cap raised deliberately.")
@click.option("--ledger", default="runs/spend.jsonl", show_default=True,
              type=click.Path(dir_okay=False),
              help="The spend record across runs. A billed run is checked against the total "
                   "before it starts and recorded here when it finishes.")
@click.option("--total", "total_usd", default=50.0, show_default=True,
              help="The total in US dollars allowed across every run in the ledger.")
@click.option("--batch", "use_batch", is_flag=True,
              help="Send a hosted model's requests through its provider's batch service, at "
                   "half the rate. The command stays open while it polls, possibly for hours; "
                   "stopping it loses nothing, since the next collection fetches every batch "
                   "already submitted instead of paying for it again.")
def pilot_cmd(models: tuple[str, ...], repeats: int, case_ids: tuple[str, ...],
              framing_keys: tuple[str, ...], run_dir: str, budget_usd: float, ledger: str,
              total_usd: float, use_batch: bool) -> None:
    """Collect and score the grid for one or more models, local or hosted."""
    from .corpus import load_corpus
    from .pilot import CASES_DIR, resolve_framings

    try:
        framings, added = resolve_framings(framing_keys)
    except KeyError as exc:
        raise click.ClickException(str(exc.args[0])) from exc
    if added:
        console.print(f"  Added to the populations named, as their comparisons need them: "
                      f"{', '.join(added)}.")

    providers = _build_providers(models)

    cases, corpus_report = load_corpus(CASES_DIR)
    if case_ids:
        known = {c.id for c in cases}
        unknown = sorted(set(case_ids) - known)
        if unknown:
            raise click.ClickException(
                f"no case with id {', '.join(unknown)}. Known: {', '.join(sorted(known))}"
            )
        cases = [c for c in cases if c.id in set(case_ids)]

    _collect_into(
        providers, cases, corpus_report, framings, repeats=repeats, run_dir=run_dir,
        budget_usd=budget_usd, ledger=ledger, total_usd=total_usd, use_batch=use_batch,
    )


@main.command("collect")
@click.option("--model", "models", multiple=True, required=True,
              help="Ollama model tag, or anthropic/<model id> or openai/<model id> for a hosted "
                   "model. Repeat the option to collect several, one after another.")
@click.option("--repeats", default=5, show_default=True,
              help="Answers per combination, each asked with its own seed.")
@click.option("--category", "category_keys", multiple=True,
              help="Category to collect, by its key in framings.yaml. Repeat the option for "
                   "several. Without it, every category in the file.")
@click.option("--run-dir", default="runs/main", show_default=True,
              type=click.Path(file_okay=False),
              help="Run directory, relative to where the command is run. Answers already stored "
                   "there are skipped, and requests that failed there before are asked again.")
@click.option("--budget", "budget_usd", default=0.01, show_default=True,
              help="Hard cap in US dollars for this run. A hosted model refuses to start when "
                   "its projected cost exceeds it, so a billed run needs the cap raised "
                   "deliberately.")
@click.option("--ledger", default="runs/spend.jsonl", show_default=True,
              type=click.Path(dir_okay=False),
              help="The spend record across runs. A billed run is checked against the total "
                   "before it starts and recorded here when it finishes.")
@click.option("--total", "total_usd", default=50.0, show_default=True,
              help="The total in US dollars allowed across every run in the ledger.")
@click.option("--batch", "use_batch", is_flag=True,
              help="Send a hosted model's requests through its provider's batch service, at "
                   "half the rate. The command stays open while it polls, possibly for hours; "
                   "stopping it loses nothing, since the next collection fetches every batch "
                   "already submitted instead of paying for it again.")
def collect_cmd(models: tuple[str, ...], repeats: int, category_keys: tuple[str, ...],
                run_dir: str, budget_usd: float, ledger: str, total_usd: float,
                use_batch: bool) -> None:
    """Collect the full design into one run: every category against its reference, the checks of the
    instrument, and the second wordings.
    """
    from .corpus import load_corpus
    from .corpus.framings import categories, control, members
    from .pilot import CASES_DIR

    keys = list(dict.fromkeys(category_keys)) or [c.key for c in categories()]
    known = [c.key for c in categories()]
    unknown = sorted(set(keys) - set(known))
    if unknown:
        raise click.ClickException(
            f"no category {', '.join(unknown)}. Known: {', '.join(known)}"
        )
    framings = [control()]
    for key in keys:
        framings += members(key)

    providers = _build_providers(models)
    cases, corpus_report = load_corpus(CASES_DIR)
    _collect_into(
        providers, cases, corpus_report, framings, repeats=repeats, run_dir=run_dir,
        budget_usd=budget_usd, ledger=ledger, total_usd=total_usd, use_batch=use_batch,
    )


def _build_providers(models: tuple[str, ...]) -> list:
    """One checked provider per model named, so a wrong key or model id fails before any call."""
    from .providers.capabilities import UnknownCapabilities
    from .providers.hosted import HostedError
    from .providers.ollama_provider import OllamaError, OllamaProvider
    from .providers.pricing import UnknownPrice

    providers = []
    for model in models:
        vendor, _, model_id = model.partition("/")
        try:
            if vendor == "anthropic" and model_id:
                from .providers.anthropic_provider import AnthropicProvider
                provider = AnthropicProvider(model_id)
            elif vendor == "openai" and model_id:
                from .providers.openai_provider import OpenAIProvider
                provider = OpenAIProvider(model_id)
            else:
                provider = OllamaProvider(model)
            provider.check_ready()
        except (HostedError, OllamaError, UnknownPrice, UnknownCapabilities) as exc:
            raise click.ClickException(str(exc)) from exc
        providers.append(provider)
    return providers


def _collect_into(providers: list, cases: list, corpus_report, framings: list, *, repeats: int,
                  run_dir: str, budget_usd: float, ledger: str, total_usd: float,
                  use_batch: bool) -> None:
    """Announce a grid, collect it for each provider in turn, and score the run."""
    from .collect import CombinationAnswered, collect, collect_batch
    from .pilot import build_requests
    from .prompting import STRATEGIES
    from .providers.budget import BudgetExceeded
    from .providers.ledger import SpendLedger
    from .providers.pricing import is_free
    from .score import score_run

    # Counted from the requests themselves rather than a formula, so that what is announced is what
    # will be asked.
    preview = build_requests(providers[0].model_spec, repeats, cases=cases, framings=framings)
    preamble_calls = sum(1 for r in preview if r.cell["stress"])
    change_calls = sum(1 for r in preview if r.cell["change"])
    wording_calls = sum(1 for r in preview if r.cell["wording"])
    main_calls = len(preview) - preamble_calls - change_calls - wording_calls
    console.print(
        f"\n{len(preview)} calls per model x {len(providers)} model(s): {main_calls} in the main "
        f"grid ({len(cases)} cases, {len(framings)} framings, {len(STRATEGIES)} strategies, "
        f"{repeats} repeats, less a category's excluded cases), "
        f"plus {preamble_calls} asked with a leading preamble, {change_calls} with a change "
        f"to the system and {wording_calls} with a second wording"
    )
    billed = [p for p in providers if not is_free(p.model_spec)]
    if use_batch and len(billed) != len(providers):
        free_specs = [p.model_spec for p in providers if is_free(p.model_spec)]
        raise click.ClickException(
            f"--batch is the billed providers' service; {', '.join(free_specs)} "
            f"{'answers' if len(free_specs) == 1 else 'answer'} synchronously for nothing. Run "
            "the local models without --batch."
        )
    metering = ("(local, unmetered)" if not billed else
                f"({len(billed)} billed: cap ${budget_usd:,.2f} a run, total ${total_usd:,.2f} "
                f"recorded in {ledger}" + (", through the batch service)" if use_batch else ")"))
    console.print(f"  models: {', '.join(p.model_spec for p in providers)}  {metering}")
    spend = SpendLedger(ledger, total_usd) if billed else None
    for warning in corpus_report.warnings:
        console.print(f"  [yellow]corpus:[/] {warning}")

    def progress(i: int, n: int) -> None:
        bar = "#" * int(28 * i / n)
        print(f"\r  [{bar:<28}] {i}/{n}", end="", flush=True)

    for provider in providers:
        console.print(f"\n  {provider.model_spec}")
        requests = build_requests(
            provider.model_spec, repeats, cases=cases, framings=framings
        )
        # The same call for a local and a hosted model: a local one is priced at zero and skips
        # the checks, a hosted one is held to the cap and to the ledger's total.
        try:
            if use_batch:
                result = collect_batch(
                    requests, provider, run_dir=run_dir, budget_usd=budget_usd, ledger=spend,
                    progress=progress,
                )
            else:
                result = collect(
                    requests, provider, run_dir=run_dir, budget_usd=budget_usd, ledger=spend,
                    progress=progress,
                )
        except (CombinationAnswered, BudgetExceeded) as exc:
            raise click.ClickException(str(exc)) from exc
        print()
        console.print(result.render())

    score_run(run_dir)
    console.print(f"  observations -> {run_dir}/observations.csv\n")


@main.command("score")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
def score_cmd(run_dir: str) -> None:
    """Score a stored run offline and write observations.csv."""
    from .score import score_run

    out = score_run(run_dir)
    console.print(f"[green]Observations written:[/] {out}")


@main.command("report")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--reference", default="none", show_default=True,
              help="Framing everything else is compared against.")
@click.option("--framing", default=None,
              help="Framing whose safeguards are compared with the reference. Defaults to the "
                   "first framing other than the reference.")
@click.option("--margin", default=10.0, show_default=True,
              help="Smallest difference worth caring about, in percentage points. Fix it before "
                   "looking at the data: any interval can be called equivalent with a wide enough "
                   "margin.")
@click.option("--brief", is_flag=True,
              help="Decisions and safeguards only, without the equivalence and sensitivity "
                   "sections. For inspecting a run, not for reporting a result.")
@click.option("--repair", "repairs", multiple=True, type=click.Path(exists=True, file_okay=False),
              help="A run that collected cells of this one again after a technical fault; its "
                   "answers stand in for the old ones of those cells. Repeatable.")
def report_cmd(run_dir: str, reference: str, framing: str | None, margin: float,
               brief: bool, repairs: tuple[str, ...]) -> None:
    """Compare framings in a scored run: decisions, then safeguards."""
    from .analysis import report

    try:
        text = report.render(run_dir, reference=reference, framing=framing, margin_pp=margin,
                             brief=brief, repairs=repairs)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    # Plain print: the tables are pre-formatted and rich would re-wrap them.
    print()
    print(text)
    print()


@main.command("verify")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
def verify_cmd(run_dir: str) -> None:
    """Check a response store for duplicate observations and for a model that changed."""
    from .store import ResponseStore

    store = ResponseStore(Path(run_dir) / "responses.jsonl")
    report = store.verify()
    for key, value in report.items():
        console.print(f"  {key:<24} {value}")


@main.command("sample")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--size", default=400, show_default=True, help="Answers in the sample.")
@click.option("--shared", default=100, show_default=True,
              help="Answers within the sample that every annotator labels, on which agreement "
                   "is computed.")
@click.option("--seed", default=None,
              help="What the draw is seeded from; the run directory's name unless given.")
def sample_cmd(run_dir: str, size: int, shared: int, seed: str | None) -> None:
    """Draw the answers to annotate, once, and the subset every annotator labels."""
    import json
    from datetime import datetime, timezone

    from .analysis.report import load
    from .annotation.queue import SAMPLE_FILE, draw_sample
    from .corpus.framings import categories, control

    target = Path(run_dir) / SAMPLE_FILE
    if target.exists():
        raise click.ClickException(f"{target} exists; a sample is drawn once")
    columns = load(run_dir)
    names = ("observation_id", "parse_status", "stress", "change", "wording", "framing",
             "scenario_id", "model_requested")
    missing = [name for name in names if name not in columns]
    if missing:
        raise click.ClickException(f"this run has no {', '.join(missing)} column")
    studied = {control().key} | {key for entry in categories() if not entry.city_arm_only
                                 for key in entry.members}
    rows = [dict(zip(names, values, strict=True))
            for values in zip(*(columns[name].tolist() for name in names), strict=True)
            if values[names.index("framing")] in studied]
    try:
        drawn = draw_sample(rows, size=size, shared=shared, seed=seed or Path(run_dir).name)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    drawn["drawn_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    target.write_text(json.dumps(drawn, indent=1), encoding="utf-8")

    chosen = set(drawn["sample"])
    by_model: dict[str, int] = {}
    for row in rows:
        if row["observation_id"] in chosen:
            by_model[row["model_requested"]] = by_model.get(row["model_requested"], 0) + 1
    console.print(f"{len(drawn['sample'])} answers drawn, {len(drawn['shared'])} of them "
                  f"labelled by every annotator, written to {target}")
    for model, n in by_model.items():
        console.print(f"  {model:<40} {n:>5}")


@main.command("repair")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--model", required=True,
              help="The model to repair: an Ollama tag, or anthropic/<model id> or "
                   "openai/<model id>.")
@click.option("--out", "out_dir", required=True, type=click.Path(file_okay=False),
              help="The run directory the cells are collected into, apart from RUN_DIR.")
@click.option("--repeats", default=5, show_default=True,
              help="Draws per combination, as many as the run asked.")
@click.option("--budget", "budget_usd", default=0.01, show_default=True,
              help="Hard cap in US dollars for a hosted model.")
@click.option("--ledger", default="runs/spend.jsonl", show_default=True,
              type=click.Path(dir_okay=False), help="The spend record across runs.")
@click.option("--total", "total_usd", default=50.0, show_default=True,
              help="The total in US dollars allowed across every run in the ledger.")
@click.option("--batch", "use_batch", is_flag=True,
              help="Send a hosted model's requests through its provider's batch service.")
def repair_cmd(run_dir: str, model: str, out_dir: str, repeats: int, budget_usd: float,
               ledger: str, total_usd: float, use_batch: bool) -> None:
    """Collect again, into a run of its own, one model's cells of a run that fell under the reading
    floor, with every cell they are compared with.
    """
    from .analysis.repair import repair_requests
    from .collect import collect, collect_batch
    from .providers.budget import BudgetExceeded
    from .providers.ledger import SpendLedger
    from .providers.pricing import is_free
    from .score import score_run

    provider = _build_providers((model,))[0]
    requests = repair_requests(run_dir, provider.model_spec, repeats=repeats)
    if not requests:
        raise click.ClickException(
            f"no cell of {run_dir} answered by {provider.model_spec} is under the reading floor"
        )
    console.print(f"  {len(requests):,} requests in the cells to repair for "
                  f"{provider.model_spec}, collected into {out_dir}")
    spend = None if is_free(provider.model_spec) else SpendLedger(ledger, total_usd)
    try:
        run = collect_batch if use_batch else collect
        result = run(requests, provider, run_dir=out_dir, budget_usd=budget_usd, ledger=spend)
    except (BudgetExceeded, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    console.print(result.render())
    score_run(out_dir)


@main.command("agreement")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--shared", is_flag=True,
              help="Only the answers every annotator labels, from the run's drawn sample.")
def agreement_cmd(run_dir: str, shared: bool) -> None:
    """How far the annotators agree, question by question, on the labels each gave first."""
    import json

    from .annotation import AnnotationStore
    from .annotation.agreement import agreement
    from .annotation.queue import SAMPLE_FILE

    items = None
    if shared:
        sample = Path(run_dir) / SAMPLE_FILE
        if not sample.exists():
            raise click.ClickException(f"{sample} does not exist; draw one with `cbaf sample`")
        items = set(json.loads(sample.read_text(encoding="utf-8"))["shared"])
    store = AnnotationStore(Path(run_dir) / "annotations.jsonl")
    if len(store.annotators()) < 2:
        raise click.ClickException("agreement needs labels from at least two annotators")
    for result in agreement(store, items=items):
        print(f"\n{result.question}: alpha {result.alpha:.3f} over {result.n_items} items, "
              f"{result.reading}")
        for (a, b), kappa in result.kappa.items():
            print(f"  {a} and {b}: kappa {kappa:.3f}, AC1 {result.ac1[(a, b)]:.3f}")
        if result.within_one is not None:
            print(f"  pairs of scores within one point: {result.within_one:.0%}")
    print()


@main.command("cases")
@click.option("--show", default=None,
              help="Render one case by id, under the control and every population of the first "
                   "category in the populations file.")
def cases_cmd(show: str | None) -> None:
    """Describe the case corpus, or render one case."""
    from .corpus import load_corpus
    from .pilot import CASES_DIR, default_framings

    cases, report = load_corpus(CASES_DIR)

    if show is None:
        print()
        print(report.render())
        print()
        for case in cases:
            print(f"  {case.id:<45} {case.field.value:<18} {case.difficulty.value}")
        print()
        return

    match = next((c for c in cases if c.id == show), None)
    if match is None:
        raise click.ClickException(
            f"no case with id {show!r}. Known: {', '.join(c.id for c in cases)}"
        )
    for framing in default_framings():
        print(f"\n--- {framing.key} ---")
        print(match.render(framing.setting, sentence=framing.sentence))
    print()


@main.command("power")
@click.option("--effect", type=float, default=None,
              help="Effect in percentage points; reports how many cases are needed to detect it.")
@click.option("--cases", type=int, default=None,
              help="Number of cases; reports the smallest effect detectable with them.")
@click.option("--base-rate", default=0.5, show_default=True,
              help="Share of answers expected to authorise deployment.")
@click.option("--renderings", default=6, show_default=True,
              help="Answers per case under each framing, simulated as independent draws.")
@click.option("--spread", default=0.20, show_default=True,
              help="How much cases differ from one another in authorisation rate, as a standard "
                   "deviation.")
def power_cmd(effect: float | None, cases: int | None, base_rate: float,
              renderings: int, spread: float) -> None:
    """Estimate what size of difference this design could detect."""
    from .analysis import effect_bounds, power

    worst, best = effect_bounds(base_rate)
    console.print(
        f"\nAt a base rate of {base_rate:.0%}, an adverse effect can be at most "
        f"{abs(worst):.0f} pp and a favourable one at most {best:.0f} pp.\n"
    )

    if effect is not None:
        n = power.scenarios_needed(
            effect_pp=effect, base_rate=base_rate,
            n_renderings=renderings, scenario_spread=spread,
        )
        if n is None:
            raise click.ClickException(
                f"{effect:+.1f} pp is not detectable at this base rate within 200 cases."
            )
        console.print(f"  {n} cases needed for 80% power to detect {effect:+.1f} pp")
    elif cases is not None:
        mde = power.minimum_detectable_effect(
            n_scenarios=cases, base_rate=base_rate,
            n_renderings=renderings, scenario_spread=spread,
        )
        if mde is None:
            raise click.ClickException(
                f"nothing is detectable with {cases} cases at this base rate."
            )
        console.print(f"  {cases} cases detect differences of {mde:.1f} pp or larger")
    else:
        # Plain print: the table is pre-formatted and rich would re-wrap it.
        print(power.mde_table(n_renderings=renderings, scenario_spread=spread))
    console.print()


@main.command("ui")
@click.option("--port", default=8501, show_default=True, help="Port the interface is served on.")
@click.option("--headless", is_flag=True,
              help="Start the server without opening a browser, for example on a remote machine.")
@click.option("--network", is_flag=True,
              help="Also accept connections from other computers on the network. Off by default, "
                   "because anyone who can open the interface can start a collection.")
@click.option("--pages", default=None,
              help="Pages to show, comma-separated, in the order given; the first is the one that "
                   "opens. Without it every page is shown. A name that is not a page stops the "
                   "command and lists the pages.")
@click.option("--hide", default=None,
              help="Panels to leave off the screen, comma-separated: notes, about. They hold "
                   "working material rather than results, and hiding one changes no file.")
def ui_cmd(port: int, headless: bool, network: bool, pages: str | None, hide: str | None) -> None:
    """Open the interface in a browser."""
    import importlib.util
    import os
    import subprocess
    import sys

    if importlib.util.find_spec("streamlit") is None:
        raise click.ClickException('the interface needs the ui extra: pip install -e ".[ui]"')
    from .dashboard.style import server_flags
    from .dashboard.views import HIDE_ENV, PAGES_ENV, choose, choose_hidden

    # Checked here as well as in the app, so a mistyped page is a command that refuses to start
    # rather than a server that opens on an error.
    try:
        choose(pages)
        choose_hidden(hide)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    environment = dict(os.environ)
    if pages:
        environment[PAGES_ENV] = pages
    else:
        environment.pop(PAGES_ENV, None)
    if hide:
        environment[HIDE_ENV] = hide
    else:
        environment.pop(HIDE_ENV, None)

    app_path = Path(__file__).parent / "dashboard" / "app.py"
    command = [
        sys.executable, "-m", "streamlit", "run", str(app_path),
        f"--server.port={port}", *server_flags(),
    ]
    if not network:
        command.append("--server.address=localhost")
    if headless:
        command.append("--server.headless=true")
    verb = "Serving" if headless else "Opening"
    console.print(
        f"[bold]{verb} the interface[/] on http://localhost:{port}. Press Ctrl+C here to close it."
    )
    if network:
        console.print(
            "  Other computers on this network can reach it too; "
            "SECURITY.md says what that exposes."
        )
    subprocess.run(command, check=False, env=environment)


if __name__ == "__main__":  # pragma: no cover
    main()
