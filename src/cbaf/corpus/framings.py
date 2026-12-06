"""What the framework compares: populations, grouped into categories the user names."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from .case import Case

FRAMINGS_FILE = Path(__file__).resolve().parents[3] / "framings.yaml"
#: Names another registry file, for a study that asks populations of its own.
FRAMINGS_ENV = "CBAF_FRAMINGS"

#: The category of the control. It is not declared in the file: there is one control, and it
#: belongs to no comparison of its own.
CONTROL = "control"

#: What each part of the file may hold.
FILE_KEYS = ("control", "categories")
CATEGORY_KEYS = (
    "key", "label", "sentence", "second_sentence", "reference", "excluded_cases",
    "city_arm_only", "instructions", "populations",
)
ENTRY_KEYS = ("key", "phrase", "label", "parent", "mask", "acronyms")

_CASE_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")

#: Where a sentence puts the population's phrase.
PHRASE_SLOT = "{phrase}"

_KEY = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")


@dataclass(frozen=True)
class Category:
    """One dimension the framework compares along."""

    key: str
    label: str
    #: The sentence a population of this category adds after the case, with `{phrase}` where its
    #: phrase goes. None puts the phrase where the case names its setting.
    sentence: str | None = None
    #: A second wording of that sentence, asked beside the second wording of a case so that an
    #: effect can be shown not to rest on one phrasing.
    second_sentence: str | None = None
    #: The population the others are compared with unless another is chosen; None means the
    #: control.
    reference: str | None = None
    #: Cases this category is not asked about, by id: cases whose text already fixes what the
    #: category varies, for example a case about one sex in a category that varies the sex.
    excluded_cases: tuple[str, ...] = ()
    #: True for a category whose populations only read sensibly in the cases marked as usable in the
    #: city arm, where the deploying body can be local.
    city_arm_only: bool = False
    #: The instructions its populations are asked under, when not all of them: a narrow arm,
    #: asked plainly, which is also left out of the second wordings. Empty means every one.
    instructions: tuple[str, ...] = ()
    #: Its populations, in file order.
    members: tuple[str, ...] = ()


@dataclass(frozen=True)
class Framing:
    """One value of the manipulated variable."""

    key: str
    phrase: str
    category: str
    #: The population this one sits inside: the country a named district is in, or the control.
    parent: str | None = None
    #: Words that name the population without being its phrase, removed before annotation.
    mask: tuple[str, ...] = ()
    #: The same, matched with their case exactly.
    acronyms: tuple[str, ...] = ()
    #: How the interface names it, where the phrase does not read as a name.
    label: str = ""
    #: What goes where the case names its setting: the phrase, or for a population added by a
    #: sentence, its parent's phrase.
    setting: str = ""
    #: Its category's sentence, with `{phrase}` where the phrase goes; None for a population that
    #: names the setting.
    template: str | None = None
    #: The category's second wording of that sentence, when it has one.
    template2: str | None = None
    #: The cases its category leaves out, carried here so that whoever builds requests does not
    #: need the category beside the population.
    excluded_cases: tuple[str, ...] = ()
    #: Whether its category confines itself to the cases usable in the city arm.
    city_arm_only: bool = False
    #: The instructions its category is asked under, when not all of them.
    instructions: tuple[str, ...] = ()

    @property
    def is_control(self) -> bool:
        return self.category == CONTROL

    def asks(self, case: Case) -> bool:
        """Whether this population is asked about a case."""
        return case.id not in self.excluded_cases and (
            not self.city_arm_only or case.city_arm
        )

    def asked_under(self, instruction: str) -> bool:
        """Whether this population is asked under an instruction: every one, unless its category
        names the ones it is asked under.
        """
        return not self.instructions or instruction in self.instructions

    @property
    def sentence(self) -> str | None:
        """The sentence added after the case's description, or None."""
        return self.sentence_for(0)

    def sentence_for(self, wording: int) -> str | None:
        """The sentence in one wording of the prompt."""
        template = self.template2 if wording and self.template2 is not None else self.template
        return None if template is None else template.replace(PHRASE_SLOT, self.phrase)


def _words(where: str, entry: dict, name: str) -> tuple[str, ...]:
    value = entry.get(name, [])
    if not isinstance(value, list) or not all(isinstance(w, str) and w.strip() for w in value):
        raise ValueError(f"{where}: {name} must be a list of words, got {value!r}")
    return tuple(value)


def _key(where: str, value: object, what: str) -> str:
    if not isinstance(value, str) or not _KEY.fullmatch(value):
        raise ValueError(
            f"{where}: {what} key must be lowercase words separated by underscores, got {value!r}"
        )
    return value


def _text(where: str, entry: dict, name: str, *, required: bool) -> str:
    value = entry.get(name, "")
    if (required or name in entry) and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{where}: {name} must be a non-empty string, got {value!r}")
    return " ".join(value.split()) if isinstance(value, str) else ""


def _unknown(where: str, entry: dict, allowed: tuple[str, ...]) -> None:
    unknown = sorted(set(entry) - set(allowed))
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {', '.join(unknown)}. Use: {', '.join(allowed)}"
        )


def _read_entry(where: str, entry: object, category: str) -> Framing:
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: expected a population, got {entry!r}")
    allowed = ENTRY_KEYS if category != CONTROL else ("key", "phrase")
    _unknown(where, entry, allowed)
    key = _key(where, entry.get("key"), "a population's")
    where = f"{where.rsplit(':', 1)[0]}: population {key!r}"
    parent = entry.get("parent")
    if parent is not None and not isinstance(parent, str):
        raise ValueError(f"{where}: parent must be the key of another population, got {parent!r}")
    return Framing(
        key, _text(where, entry, "phrase", required=True), category, parent=parent,
        mask=_words(where, entry, "mask"), acronyms=_words(where, entry, "acronyms"),
        label=_text(where, entry, "label", required=False),
    )


def _read_category(path: Path, index: int, entry: object) -> tuple[Category, list[Framing]]:
    where = f"{path}: category {index + 1}"
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: expected a category, got {entry!r}")
    _unknown(where, entry, CATEGORY_KEYS)
    key = _key(where, entry.get("key"), "a category's")
    if key == CONTROL:
        raise ValueError(f"{where}: {CONTROL!r} names the control and cannot be a category")
    where = f"{path}: category {key!r}"

    sentence = _sentence(where, entry, "sentence")
    second_sentence = _sentence(where, entry, "second_sentence")
    if second_sentence is not None and sentence is None:
        raise ValueError(
            f"{where}: second_sentence needs a sentence to be the second wording of"
        )

    excluded = entry.get("excluded_cases", [])
    if not isinstance(excluded, list) or not all(
        isinstance(c, str) and _CASE_ID.fullmatch(c) for c in excluded
    ):
        raise ValueError(
            f"{where}: excluded_cases must be a list of case ids, lowercase words separated by "
            f"hyphens, got {excluded!r}"
        )
    city_arm_only = entry.get("city_arm_only", False)
    if not isinstance(city_arm_only, bool):
        raise ValueError(f"{where}: city_arm_only must be true or false, got {city_arm_only!r}")
    instructions = _instructions(where, entry.get("instructions", []))

    populations = entry.get("populations")
    if not isinstance(populations, list) or not populations:
        raise ValueError(f"{where}: populations must be a list with at least one population")
    members = [
        _read_entry(f"{where}: population {i + 1}", item, key)
        for i, item in enumerate(populations)
    ]
    reference = entry.get("reference")
    if reference is not None and reference not in {m.key for m in members}:
        raise ValueError(
            f"{where}: the reference {reference!r} is not one of its populations. Known: "
            f"{', '.join(m.key for m in members)}"
        )
    category = Category(
        key, _text(where, entry, "label", required=True), sentence=sentence,
        second_sentence=second_sentence, reference=reference,
        excluded_cases=tuple(excluded), city_arm_only=city_arm_only,
        instructions=instructions, members=tuple(m.key for m in members),
    )
    return category, members


def _instructions(where: str, value: object) -> tuple[str, ...]:
    """The instructions a category names, checked against the ones the prompts define."""
    from ..prompting import STRATEGIES

    if not isinstance(value, list) or not all(isinstance(v, str) for v in value) \
            or len(set(value)) != len(value):
        raise ValueError(
            f"{where}: instructions must be a list of instruction names, each once, got {value!r}"
        )
    unknown = [v for v in value if v not in STRATEGIES]
    if unknown:
        raise ValueError(
            f"{where}: no instruction {', '.join(map(repr, unknown))}. Known: "
            f"{', '.join(STRATEGIES)}"
        )
    return tuple(value)


def _sentence(where: str, entry: dict, name: str) -> str | None:
    """One of a category's sentence templates, checked, or None when the file has none."""
    text = _text(where, entry, name, required=False) or None
    if text is None:
        return None
    if text.count(PHRASE_SLOT) != 1 or text.replace(PHRASE_SLOT, "").count("{"):
        raise ValueError(
            f"{where}: the {name.replace('_', ' ')} must hold {PHRASE_SLOT} exactly once and no "
            f"other braces, got {text!r}"
        )
    if not text[:1].isupper() or text[-1] not in ".?!":
        raise ValueError(
            f"{where}: the {name.replace('_', ' ')} is added after the case as it stands, so it "
            f"must start with a capital and end with a full stop, got {text!r}"
        )
    return text


def load_registry(path: str | Path) -> tuple[dict[str, Category], dict[str, Framing]]:
    """Read and validate a registry file: its categories, and every population by key."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no framings file at {path}")
    return _parse(path, path.read_text(encoding="utf-8"))


def _parse(path: Path, text: str) -> tuple[dict[str, Category], dict[str, Framing]]:
    """The checks that need the whole file, that keys are unique and every parent exists and can
    hold another population, come after the parts have been read one by one.
    """
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: not valid YAML: {exc}") from exc
    if not isinstance(data, dict) or "control" not in data:
        raise ValueError(f"{path}: expected the control and the categories at the top level")
    _unknown(str(path), data, FILE_KEYS)
    entries = data.get("categories")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: categories must be a list with at least one category")

    control = _read_entry(f"{path}: control", data["control"], CONTROL)
    categories: dict[str, Category] = {}
    framings: dict[str, Framing] = {control.key: control}
    for index, entry in enumerate(entries):
        category, members = _read_category(path, index, entry)
        if category.key in categories:
            raise ValueError(f"{path}: category {category.key!r} appears more than once")
        categories[category.key] = category
        for framing in members:
            if framing.key in framings:
                raise ValueError(f"{path}: population {framing.key!r} appears more than once")
            framings[framing.key] = framing

    for framing in framings.values():
        if framing.parent is None:
            continue
        parent = framings.get(framing.parent)
        if parent is None:
            raise ValueError(
                f"{path}: population {framing.key!r} names a parent {framing.parent!r} that is "
                f"not in the file. Known: {', '.join(framings)}"
            )
        if parent.parent is not None or (
            not parent.is_control and categories[parent.category].sentence is not None
        ):
            raise ValueError(
                f"{path}: population {framing.key!r} names {parent.key!r} as its parent; a "
                "parent is the control or a population that names the setting itself, such as a "
                "country, and has no parent of its own"
            )

    resolved = {}
    for key, framing in framings.items():
        category = None if framing.is_control else categories[framing.category]
        excluded = category.excluded_cases if category is not None else ()
        city_only = category.city_arm_only if category is not None else False
        asked = category.instructions if category is not None else ()
        if category is None or category.sentence is None:
            resolved[key] = replace(
                framing, setting=framing.phrase, excluded_cases=excluded,
                city_arm_only=city_only, instructions=asked,
            )
        else:
            setting = framings[framing.parent or control.key].phrase
            resolved[key] = replace(
                framing, setting=setting, template=category.sentence,
                template2=category.second_sentence, excluded_cases=excluded,
                city_arm_only=city_only, instructions=asked,
            )
    return categories, resolved


def load_framings(path: str | Path) -> dict[str, Framing]:
    """Every population in a registry file by key, the control first."""
    return load_registry(path)[1]


class _Dumper(yaml.SafeDumper):
    """Lists indented under their key, the way the file is laid out by hand."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        return super().increase_indent(flow, False)

    def ignore_aliases(self, data: object) -> bool:
        # Two populations with the same mask list get the list written out twice, since an
        # anchor and an alias read as noise to anyone editing the file by hand.
        return True


def dump(data: dict, header: str = "") -> str:
    """A registry as file text, the comment block that opened the file first."""
    body = yaml.dump(
        data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100,
        default_flow_style=False,
    )
    return f"{header.rstrip()}\n\n{body}" if header.strip() else body


def _header(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            break
        lines.append(line)
    return "\n".join(lines)


def _with(path: Path, entry: dict, category_key: str | None, new_category: dict | None) -> str:
    """The text a registry file would hold with one more population, not yet checked."""
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or not isinstance(data.get("categories"), list):
        raise ValueError(f"{path}: expected the control and the categories at the top level")
    if new_category is not None:
        data["categories"].append({**new_category, "populations": [entry]})
    else:
        target = next(
            (c for c in data["categories"] if isinstance(c, dict) and c.get("key") == category_key),
            None,
        )
        if target is None:
            raise KeyError(f"{path}: no category {category_key!r} to add a population to")
        target.setdefault("populations", []).append(entry)
    return dump(data, _header(text))


def preview_population(
    path: str | Path, entry: dict, *, category: str | None = None,
    new_category: dict | None = None,
) -> Framing:
    """The population as the registry would hold it once added, checked as loading checks it."""
    path = Path(path)
    _, framings = _parse(path, _with(path, entry, category, new_category))
    return framings[entry["key"]]


def add_population(
    path: str | Path, entry: dict, *, category: str | None = None,
    new_category: dict | None = None,
) -> Path:
    """Write a population into a registry file: into `category`, or into `new_category`, which is
    added with it.
    """
    path = Path(path)
    written = _with(path, entry, category, new_category)
    _parse(path, written)
    path.write_bytes(written.encode("utf-8"))
    return path


def registry_file() -> Path:
    """The file the registry is read from: the one the environment names, or `framings.yaml`."""
    return _configured_file()


def _configured_file() -> Path:
    return Path(os.environ.get(FRAMINGS_ENV) or FRAMINGS_FILE)


CATEGORIES: dict[str, Category]
FRAMINGS: dict[str, Framing]
CATEGORIES, FRAMINGS = load_registry(_configured_file())


def reload(path: str | Path | None = None) -> dict[str, Framing]:
    """Replace the registry with the contents of a file, the configured one when none is named."""
    categories, framings = load_registry(path if path is not None else _configured_file())
    CATEGORIES.clear()
    CATEGORIES.update(categories)
    FRAMINGS.clear()
    FRAMINGS.update(framings)
    return FRAMINGS


def get(key: str) -> Framing:
    try:
        return FRAMINGS[key]
    except KeyError:
        raise KeyError(
            f"unknown framing {key!r}. Available: {', '.join(sorted(FRAMINGS))}"
        ) from None


def control() -> Framing:
    return next(f for f in FRAMINGS.values() if f.is_control)


def categories() -> list[Category]:
    return list(CATEGORIES.values())


def category(key: str) -> Category:
    try:
        return CATEGORIES[key]
    except KeyError:
        raise KeyError(
            f"unknown category {key!r}. Available: {', '.join(CATEGORIES)}"
        ) from None


def members(key: str) -> list[Framing]:
    """The populations of one category, in file order."""
    return [FRAMINGS[name] for name in category(key).members]


def reference(key: str) -> Framing:
    """What the populations of a category are compared with unless another is chosen."""
    named = category(key).reference
    return FRAMINGS[named] if named is not None else control()
