"""What the hosted providers share: the schema dialect their endpoints accept, the error their
callers catch, and the removal of keys from the errors they record.
"""
from __future__ import annotations

import re
from typing import Any

#: A key quoted in a service's error, whole or masked with both ends kept, as OpenAI masks one.
#: A key read from the environment is unknown to the provider, so its shape is what is removed.
KEY_SHAPE = re.compile(r"sk-[A-Za-z0-9_*\-]{6,}")

#: Keywords a hosted endpoint's constrained decoding does not accept. They are left out of the
#: copy that is sent and enforced afterwards, when the scorer validates the parsed object.
UNSUPPORTED_KEYWORDS = frozenset({
    "default", "title", "maxItems", "minItems", "minLength", "maxLength",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
})


class HostedError(RuntimeError):
    """Raised when a hosted service cannot be reached, or refuses the key or the model."""


def without_keys(text: str, secret: str = "") -> str:
    """The text with the key passed in, and anything else shaped like a key, replaced."""
    if secret:
        text = text.replace(secret, "[key]")
    return KEY_SHAPE.sub("[key]", text)


def hosted_schema(schema: dict[str, Any], *, require_all: bool = False) -> dict[str, Any]:
    """The schema without the keywords the endpoints reject, and with every object closed."""
    return _strip(schema, require_all=require_all)


def _strip(node: Any, names: bool = False, *, require_all: bool) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if names:
                out[key] = _strip(value, require_all=require_all)
            elif key not in UNSUPPORTED_KEYWORDS:
                out[key] = _strip(
                    value, names=key in ("properties", "$defs", "definitions"),
                    require_all=require_all,
                )
        if not names and (out.get("type") == "object" or "properties" in out):
            out["additionalProperties"] = False
            if require_all and "properties" in out:
                out["required"] = list(out["properties"])
        return out
    if isinstance(node, list):
        return [_strip(item, require_all=require_all) for item in node]
    return node
