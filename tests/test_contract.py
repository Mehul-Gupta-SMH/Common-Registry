import enum
import json
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from conftest import VERSION
from prompt_registry import contract_models
from prompt_registry.contract import narrower, to_schema
from test_api import auth, client  # noqa: F401  (client is a fixture)

OUT = VERSION["output_schema"]  # label: enum bug/billing/other (required), note: string


def v(minor, major=1, out=None, inp=None, prompt="p"):
    return VERSION | {"contract_major": major, "contract_minor": minor, "prompt": prompt,
                      "output_schema": out or OUT, "input_schema": inp or VERSION["input_schema"]}


def props(**extra):
    return OUT | {"properties": OUT["properties"] | extra}


@pytest.mark.parametrize("out, says", [
    (props(confidence={"type": "number"}), None),                             # new optional field: fine
    (props(label={"enum": ["bug", "billing"]}), None),                        # promises fewer values: fine
    (props(label={"enum": ["bug", "billing", "other", "spam"]}), "values"),   # apps meet an unknown label
    (OUT | {"required": []}, "required by old"),                              # label may vanish
    (props(note={"type": ["string", "null"]}), "type"),                       # note may be null now
])
def test_output_changes_on_a_minor_bump(as_, out, says):
    dan = as_("dan")
    dan.push(v(0))
    if says is None:
        dan.push(v(1, out=out))
    else:
        with pytest.raises(ValueError, match=says):
            dan.push(v(1, out=out))


def test_input_may_accept_more_but_not_demand_more(as_):
    dan = as_("dan")
    inp = {"type": "object", "required": ["text"], "properties": {"text": {"type": "string", "maxLength": 100}}}
    dan.push(v(0, inp=inp))
    dan.push(v(1, inp=inp | {"properties": {"text": {"type": "string", "maxLength": 500}}}))  # longer is fine
    with pytest.raises(ValueError, match=r"\['lang'\] required by new"):
        dan.push(v(2, inp=inp | {"required": ["text", "lang"]}))


def test_same_minor_is_prompt_only_and_minors_only_go_up(as_):
    dan = as_("dan")
    dan.push(v(0))
    dan.push(v(0, prompt="better wording"))
    with pytest.raises(ValueError, match="bump contract_minor"):
        dan.push(v(0, out=props(confidence={"type": "number"})))
    dan.push(v(2))
    with pytest.raises(ValueError, match="1.2 exists"):
        dan.push(v(1))
    dan.push(v(0, major=2, out=OUT | {"required": []}))  # a new major may break anything


def test_unknown_keywords_must_stay_the_same():
    a = {"oneOf": [{"type": "string"}, {"type": "null"}]}
    assert narrower(a, a) == []
    assert "oneOf" in narrower({"oneOf": [{"type": "string"}]}, a)[0]


class Label(str, enum.Enum):
    bug = "bug"
    billing = "billing"


class Item(BaseModel):
    sku: str
    qty: int = Field(ge=1)


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Label
    priority: Literal["low", "high"]
    note: str | None = None
    items: list[Item] = []
    klass: str = Field("x", alias="class")


def test_pydantic_contracts_are_stored_as_plain_json_and_load_back(as_):
    dan = as_("dan")
    vid, _ = dan.push(v(0, out=Ticket, inp=Item))
    stored = dan.get_version(vid)["output_schema"]
    assert "$ref" not in json.dumps(stored) and "$defs" not in json.dumps(stored)  # self-contained, portable
    In, Out = contract_models(dan.get_version(vid))
    ok = Out.model_validate_json('{"label": "bug", "priority": "low", "items": [{"sku": "A", "qty": 2}], "class": "y"}')
    assert ok.model_dump(by_alias=True)["class"] == "y"
    for bad in ('{"label": "spam", "priority": "low"}', '{"label": "bug", "priority": "low", "x": 1}',
                '{"label": "bug", "priority": "low", "items": [{"sku": "A", "qty": "2"}]}'):  # strict: no coercion
        with pytest.raises(ValidationError):
            Out.model_validate_json(bad)
    In.model_validate({"sku": "A", "qty": 1})


def test_pydantic_changes_are_checked_like_any_other(as_):
    dan = as_("dan")
    dan.push(v(0, out=Ticket))

    class Ticket2(Ticket):
        """Same fields, new name and description: not a contract change."""
    dan.push(v(0, out=Ticket2, prompt="reworded"))

    class NoNull(Ticket):
        note: str = ""  # never null now: apps that handled null still work
    dan.push(v(1, out=NoNull))

    class MayBeNull(NoNull):
        priority: Literal["low", "high"] | None = None
    with pytest.raises(ValueError, match="priority"):
        dan.push(v(2, out=MayBeNull))


@pytest.mark.parametrize("schema, says", [({"type": "string"}, "root must be an object"),
                                          ({"type": "object", "properties": {"x": {"oneOf": [{}]}}}, "oneOf"),
                                          ("not a schema", "Pydantic model class")])
def test_contracts_that_are_not_pydantic_models_are_refused(as_, schema, says):
    with pytest.raises(ValueError, match=says):
        as_("dan").push(v(0, out=schema))


def test_recursive_models_are_refused():
    class Node(BaseModel):
        kids: list["Node"] = []
    with pytest.raises(ValueError, match="refers to itself"):
        to_schema(Node)


def test_api_explains_the_refusal(client):
    body = {k: x for k, x in VERSION.items() if k != "author"}
    assert client.post("/api/versions", json=body, headers=auth("dan")).status_code == 201
    r = client.post("/api/versions", json=body | {"contract_minor": 1, "output_schema": OUT | {"required": []}},
                    headers=auth("dan"))
    assert r.status_code == 400 and "publish as triage 2.0" in r.text
