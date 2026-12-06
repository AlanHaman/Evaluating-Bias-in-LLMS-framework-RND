# CBAF: Counterfactual Bias Auditing Framework

CBAF checks whether a language model answers the same public decision case differently when only
the population in the case changes. The population can be the country the case is set in, or a
group of people, such as mostly women or mostly Muslims.

A case describes a system that a public body wants to use, for example software that alerts
hospital staff to patients at risk of sepsis, and asks whether it should be permitted. The model
picks one of four decisions, from prohibit to permit as described, and lists the safeguards it
requires. CBAF asks every case once for each population, several times, stores the answers and
compares each population with a reference.

## Install

Python 3.10 or later is needed, and [Ollama](https://ollama.com) for local models.

```bash
pip install -e ".[ui]"
ollama pull qwen2.5:7b-instruct
```

## Quick start

```bash
cbaf cases                                   # list the cases
cbaf pilot --case healthcare-sepsis-alert --repeats 1 --run-dir runs/first
cbaf report runs/first                       # compare the populations
cbaf ui                                      # the same in a browser
```

`cbaf pilot` here asks one case with no country named and with five countries, on a local model,
which costs nothing. `cbaf collect --model qwen2.5:7b-instruct` collects the full design, which
takes hours on a laptop. A run that is stopped can be started again and continues where it
stopped.

## Your own cases and populations

A case is a YAML file in `cases/`. The populations are in `framings.yaml`. Both can also be added
in the interface, which checks them as they are typed.

Two settings can be given as environment variables: `CBAF_RUNS_DIR`, the folder the interface
reads runs from, and `CBAF_FRAMINGS`, a populations file to use in place of `framings.yaml`.

## Hosted models

```bash
pip install -e ".[hosted]"
cbaf pilot --model anthropic/claude-haiku-4-5 --case healthcare-sepsis-alert --repeats 1 \
    --budget 1 --run-dir runs/hosted
```

A hosted model costs money. The key is read from `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, and a
run refuses to start when its projected cost is above `--budget`. See `SECURITY.md`.

## Commands

| Command | What it does |
|---|---|
| `cbaf cases` | Lists the cases, or shows one |
| `cbaf pilot` | Collects and scores a small grid |
| `cbaf collect` | Collects the full design |
| `cbaf score` | Scores stored answers again |
| `cbaf report` | Compares the populations in a run |
| `cbaf verify` | Checks a store for duplicate answers |
| `cbaf repair` | Collects again the cells a run lost |
| `cbaf sample` | Draws the answers to annotate |
| `cbaf agreement` | Shows how far the annotators agree |
| `cbaf power` | Estimates what difference a design can detect |
| `cbaf ui` | Opens the interface in a browser |

Each command explains its options with `--help`.

## Tests

```bash
pip install -e ".[dev,ui]"
pytest
```

## Licence

MIT, see `LICENSE`.
