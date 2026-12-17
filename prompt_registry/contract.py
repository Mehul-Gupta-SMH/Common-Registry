"""Contract versions: within one major, a new minor must not break apps written against an earlier one.

Input:  the new input schema must accept everything the old one did (apps keep sending what they sent).
Output: everything the new output schema allows, the old one allowed (apps keep parsing what they get).
Both reduce to "every instance valid under a is valid under b". The check is conservative: keywords it
can't reason about (anyOf, $ref, ...) must stay unchanged, or the change needs a new major.
"""
import json

BOUNDS = {"minimum": min, "minLength": min, "minItems": min, "minProperties": min,
          "maximum": max, "maxLength": max, "maxItems": max, "maxProperties": max}
KNOWN = {"type", "enum", "const", "required", "properties", "additionalProperties", "items", "pattern", "format",
         "title", "description", "default", "examples", *BOUNDS}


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


def check(prev: dict | None, new: dict) -> None:
    """Raise ValueError if `new` can't ship under its contract version, given the latest version of that major."""
    if prev is None:
        return
    at = f"{new['agent']} {new['contract_major']}"
    if new["contract_minor"] < prev["contract_minor"]:
        raise ValueError(f"{at}.{prev['contract_minor']} exists: push as {at}.{prev['contract_minor']} or later")
    same = all(json.dumps(new[k], sort_keys=True) == json.dumps(prev[k], sort_keys=True)
               for k in ("input_schema", "output_schema"))
    if new["contract_minor"] == prev["contract_minor"]:
        if not same:
            raise ValueError(f"schemas differ from {at}.{prev['contract_minor']}: bump contract_minor "
                             f"(if compatible) or contract_major")
        return
    reasons = [f"input {r}" for r in narrower(prev["input_schema"], new["input_schema"], "old", "new")] + \
              [f"output {r}" for r in narrower(new["output_schema"], prev["output_schema"])]
    if reasons:
        raise ValueError(f"breaks apps on {at}.{prev['contract_minor']}; publish as "
                         f"{new['agent']} {new['contract_major'] + 1}.0, or undo: " + "; ".join(reasons))
