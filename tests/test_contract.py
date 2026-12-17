import pytest

from conftest import VERSION
from prompt_registry.contract import narrower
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
    a = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert narrower(a, a) == []
    assert "anyOf" in narrower({"anyOf": [{"type": "string"}]}, a)[0]


def test_api_explains_the_refusal(client):
    body = {k: x for k, x in VERSION.items() if k != "author"}
    assert client.post("/api/versions", json=body, headers=auth("dan")).status_code == 201
    r = client.post("/api/versions", json=body | {"contract_minor": 1, "output_schema": OUT | {"required": []}},
                    headers=auth("dan"))
    assert r.status_code == 400 and "publish as triage 2.0" in r.text
