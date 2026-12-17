"""Contracts: written as Pydantic models, stored as plain JSON Schema so any language can read them.

to_schema() turns a Pydantic model class (or a JSON Schema) into the stored form: self-contained, with nested
models and enums inlined. to_model() turns a stored schema back into a strict Pydantic model; a schema that
can't make that round trip is refused, so every stored contract is a Pydantic model.

Versions: within one major, a new minor must not break apps written against an earlier one.

Input:  the new input schema must accept everything the old one did (apps keep sending what they sent).
Output: everything the new output schema allows, the old one allowed (apps keep parsing what they get).
Both reduce to "every instance valid under a is valid under b". The check is conservative: keywords it
can't reason about (oneOf, allOf, ...) must stay unchanged, or the change needs a new major.
"""
import keyword
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, create_model

BOUNDS = {"minimum": min, "minLength": min, "minItems": min, "minProperties": min,
          "maximum": max, "maxLength": max, "maxItems": max, "maxProperties": max}
KNOWN = {"type", "enum", "const", "required", "properties", "additionalProperties", "items", "pattern", "format",
         "title", "description", "default", "examples", "anyOf", *BOUNDS}
NOTES = {"title", "description", "examples"}
SIMPLE = {"string": str, "integer": int, "number": float, "boolean": bool, "null": type(None)}
FIELD = {"minimum": "ge", "maximum": "le", "minLength": "min_length", "maxLength": "max_length",
         "minItems": "min_length", "maxItems": "max_length", "pattern": "pattern"}
LOADABLE = KNOWN - {"minProperties", "maxProperties"}


def inline(s, defs, seen=()):
    """Replace local $refs (Pydantic's nested models and enums) with what they point to, and drop $defs."""
    if isinstance(s, list):
        return [inline(x, defs, seen) for x in s]
    if not isinstance(s, dict):
        return s
    if "$ref" in s:
        name = s["$ref"].removeprefix("#/$defs/")
        if name not in defs:
            raise ValueError(f"can't resolve $ref {s['$ref']}: a contract must be self-contained")
        if name in seen:
            raise ValueError(f"{name} refers to itself: recursive contracts can't be stored")
        rest = {k: v for k, v in s.items() if k != "$ref"}
        return {**inline(defs[name], defs, seen + (name,)), **inline(rest, defs, seen)}
    return {k: inline(v, defs, seen) for k, v in s.items() if k != "$defs"}


def to_schema(contract) -> dict:
    """A Pydantic model class or a JSON Schema dict -> the stored JSON Schema. Refuses what isn't a Pydantic model."""
    if isinstance(contract, type) and issubclass(contract, BaseModel):
        contract = contract.model_json_schema()
    if not isinstance(contract, dict):
        raise ValueError("a contract is a Pydantic model class or its JSON Schema")
    schema = inline(contract, contract.get("$defs", {}))
    try:
        to_model(schema)
    except ValueError:
        raise
    except Exception as e:  # Pydantic refusing the model it was asked to build
        raise ValueError(f"contract can't be loaded as a Pydantic model: {e}") from None
    return schema


def _type(s, name):
    """JSON Schema -> Python type annotation, for the subset Pydantic itself generates."""
    if s is True or s == {}:
        return Any
    if not isinstance(s, dict) or (bad := sorted(set(s) - LOADABLE)):
        raise ValueError(f"{name}: {bad if isinstance(s, dict) else s} can't be expressed as a Pydantic field")
    if "anyOf" in s:
        rest = {k: v for k, v in s.items() if k != "anyOf"}
        return Union[tuple(_type({**rest, **x}, name) for x in s["anyOf"])]
    if "const" in s or "enum" in s:
        return Literal[tuple(s["enum"]) if "enum" in s else s["const"]]
    t = s.get("type", "object" if "properties" in s else None)
    if isinstance(t, list):
        return Union[tuple(_type({**s, "type": x}, name) for x in t)]
    if t == "object":
        extra = s.get("additionalProperties")
        if not s.get("properties") and isinstance(extra, dict):
            return dict[str, _type(extra, name + "Value")]
        return to_model(s, name)
    if t == "array":
        typ = list[_type(s.get("items", {}), name + "Item")]
    elif t in SIMPLE:
        typ = SIMPLE[t]
    else:
        raise ValueError(f"{name}: type {t!r} can't be expressed as a Pydantic field")
    bounds = {FIELD[k]: v for k, v in s.items() if k in FIELD}
    return Annotated[typ, Field(**bounds)] if bounds else typ


def to_model(schema: dict, name: str = "Contract") -> type[BaseModel]:
    """A stored contract -> a strict Pydantic model (no type coercion, like the JSON Schema check in evals)."""
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        raise ValueError(f"{name}: a contract's root must be an object, as a Pydantic model is")
    fields = {}
    for i, (k, sub) in enumerate(schema.get("properties", {}).items()):
        typ = _type(sub, name + "".join(w.title() for w in k.replace("-", "_").split("_") if w))
        default = ... if k in schema.get("required", []) else sub.get("default") if isinstance(sub, dict) else None
        if k.isidentifier() and not keyword.iskeyword(k) and not k.startswith("_") and not hasattr(BaseModel, k):
            fields[k] = (typ, default)
        else:  # JSON names Python can't use as attributes ("class", "my-key", "json") keep their name as an alias
            fields[f"field_{i}"] = (typ, Field(default, alias=k))
    extra = "forbid" if schema.get("additionalProperties") is False else "allow"
    return create_model(schema.get("title", name), __config__=ConfigDict(extra=extra, strict=True,
                                                                          populate_by_name=True), **fields)


def models(version: dict) -> tuple[type[BaseModel], type[BaseModel]]:
    """(Input, Output) Pydantic models of a stored version, e.g. Output.model_validate_json(reply)."""
    base = "".join(w.title() for w in version["agent"].replace("-", ".").replace("_", ".").split(".") if w)
    return to_model(version["input_schema"], base + "Input"), to_model(version["output_schema"], base + "Output")


def _types(s):
    t = s.get("type")
    return None if t is None else {t} if isinstance(t, str) else set(t)


def narrower(a, b, la="new", lb="old", path="") -> list[str]:
    """Reasons some instance valid under schema a (labelled la) may be invalid under b (lb). Empty: a is within b."""
    at = path or "root"
    if b is True or b == {} or a == b or a is False:
        return []
    if b is False or a is True:
        return [f"{at}: {la} accepts anything, {lb} did not"]
    if "anyOf" in a:  # every alternative of a must fit b
        rest = {k: v for k, v in a.items() if k != "anyOf"}
        return [r for x in a["anyOf"] for r in narrower({**rest, **x}, b, la, lb, path)]
    if "anyOf" in b:  # a must fit b's shared part and at least one of its alternatives
        rest = {k: v for k, v in b.items() if k != "anyOf"}
        tries = [narrower(a, {**rest, **x}, la, lb, path) for x in b["anyOf"]]
        return min(tries, key=len)
    out = [f"{at}: '{k}' differs (can't check it; keep it the same)"
           for k in sorted((set(a) | set(b)) - KNOWN) if a.get(k) != b.get(k)]
    ta, tb = _types(a), _types(b)
    if tb is not None and (ta is None or not all(t in tb or (t == "integer" and "number" in tb) for t in ta)):
        out.append(f"{at}: {la} type {sorted(ta) if ta else 'any'} is not within {lb} type {sorted(tb)}")
    for k in ("enum", "const"):
        if k in b:
            allowed = b[k] if k == "enum" else [b[k]]
            mine = a["enum"] if "enum" in a else [a["const"]] if "const" in a else None
            if mine is None or any(v not in allowed for v in mine):
                out.append(f"{at}: {la} values {mine if mine is not None else 'any'} not within {lb} {allowed}")
    for k, tighter in BOUNDS.items():
        if k in b and (k not in a or (a[k] < b[k] if tighter is min else a[k] > b[k])):
            out.append(f"{at}: {la} {k} {a.get(k, 'unset')} is looser than {lb} {b[k]}")
    for k in ("pattern", "format"):
        if k in b and a.get(k) != b[k]:
            out.append(f"{at}: {k} {lb} {b[k]!r}, {la} {a.get(k)!r}")
    if missing := sorted(set(b.get("required", [])) - set(a.get("required", []))):
        out.append(f"{at}: {missing} required by {lb}, not by {la}")
    pa, pb = a.get("properties", {}), b.get("properties", {})
    for k in sorted(pa.keys() & pb.keys()):
        out += narrower(pa[k], pb[k], la, lb, f"{path}.{k}" if path else k)
    if b.get("additionalProperties") is False:
        if extra := sorted(pa.keys() - pb.keys()):
            out.append(f"{at}: {la} has fields {extra} that {lb} did not allow")
        if a.get("additionalProperties") is not False:
            out.append(f"{at}: {la} allows extra fields, {lb} did not")
    elif isinstance(b.get("additionalProperties"), dict):
        for k in sorted(pa.keys() - pb.keys()):
            out += narrower(pa[k], b["additionalProperties"], la, lb, f"{path}.{k}" if path else k)
    if "items" in b:
        out += narrower(a.get("items", True), b["items"], la, lb, f"{path}[]" if path else "[]")
    return out


def _bare(s, names=False):
    """A schema without its labels (title, description, ...): renaming a class or rewording a docstring isn't a change."""
    if isinstance(s, list):
        return [_bare(x) for x in s]
    if not isinstance(s, dict):
        return s
    return {k: _bare(v, k == "properties") for k, v in s.items() if names or k not in NOTES}


def check(prev: dict | None, new: dict) -> None:
    """Raise ValueError if `new` can't ship under its contract version, given the latest version of that major."""
    if prev is None:
        return
    at = f"{new['agent']} {new['contract_major']}"
    if new["contract_minor"] < prev["contract_minor"]:
        raise ValueError(f"{at}.{prev['contract_minor']} exists: push as {at}.{prev['contract_minor']} or later")
    same = all(_bare(new[k]) == _bare(prev[k]) for k in ("input_schema", "output_schema"))
    if new["contract_minor"] == prev["contract_minor"]:
        if not same:
            raise ValueError(f"schemas differ from {at}.{prev['contract_minor']}: bump contract_minor "
                             f"(if compatible) or contract_major")
        return
    reasons = [f"input {r}" for r in narrower(prev["input_schema"], new["input_schema"], "old", "new")] + \
              [f"output {r}" for r in narrower(new["output_schema"], prev["output_schema"])]
    if reasons := list(dict.fromkeys(reasons)):
        raise ValueError(f"breaks apps on {at}.{prev['contract_minor']}; publish as "
                         f"{new['agent']} {new['contract_major'] + 1}.0, or undo: " + "; ".join(reasons))
