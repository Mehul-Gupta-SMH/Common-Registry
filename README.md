# Common-Registry

Store, version, evaluate and release agent prompts with their input/output contracts. A library, CLI, HTTP API
and web UI over your own Postgres and model gateway. Design: [DESIGN.md](DESIGN.md).

## Set up

```bash
pip install .
export REGISTRY_URL="postgresql://admin@db/registry"
registry init-db --roles          # roles.sql (needs an admin) then schema.sql
```

Then give each person their own login in one or more roles. Deployment history records the login, so never share one.

| Role | Can |
| --- | --- |
| `developer` | push versions, add visible test cases, read runs (not raw outputs) |
| `approver` | everything a developer can, plus enable/disable/promote in dev, uat and prod |
| `curator` | add hidden test cases, read raw outputs, label outputs |
| `eval_job` | run evaluations, record results, enable in dev on a pass |

```sql
create role alice login password '...' in role approver;
create role ci login password '...' in role eval_job;
```

## Use

**Agent apps** fetch the live prompt: `GET /api/prompts/{agent}?contract_major=1&env=prod`, or in Python
`get_prompt(PostgresStore(url), "triage", 1, "prod")`, which falls back to the last good version if the database fails.

**Contracts** are Pydantic models, stored as plain JSON Schema so any language can read them:

```python
class Ticket(BaseModel):
    label: Literal["bug", "billing", "other"]
    note: str | None = None

store.push(dict(agent="triage", contract_major=1, contract_minor=0, prompt="...", model="anthropic/claude-opus-5-5",
                params={}, input_schema=TicketIn, output_schema=Ticket, author="dan"))

Input, Output = contract_models(get_prompt(store, "triage", 1))   # strict Pydantic models, rebuilt from the JSON
answer = Output.model_validate_json(reply)
```

Nested models and enums are inlined, so each stored schema is self-contained. A JSON Schema pushed through the API
or CLI must load back as a Pydantic model (object root, no `oneOf`/`allOf`/`not`, no recursion) or the push is refused.

**Server** (API + UI at `/`, OpenAPI docs at `/docs`):

```bash
export REGISTRY_DATABASE_URL="host=db dbname=registry"        # no user: each request logs in as the caller
export EVAL_DATABASE_URL="postgresql://ci:...@db/registry"    # the eval_job login that runs evaluations
export ANTHROPIC_API_KEY="..." OPENAI_API_KEY="..."        # keys for whichever providers your versions use
# optional: send every call through one gateway or LiteLLM proxy instead
# export MODEL_GATEWAY_URL="https://gateway/v1" MODEL_GATEWAY_KEY="..."
registry serve --host 0.0.0.0 --port 8000
```

**Models.** Every model call (prompt versions and judges) goes through [LiteLLM](https://docs.litellm.ai), so a
version's `model` is any LiteLLM model name: `anthropic/claude-opus-5-5`, `gpt-4o`, `gemini/gemini-2.5-pro`,
`openai/<name>` for an OpenAI-compatible server. `params` are passed through as-is. Rate limits, 5xx errors and
dropped connections are retried with backoff (Retry-After honoured); other errors fail the run with the provider's reason.

**No API key?** `claude-code/<model>` (`claude-code/haiku`, `claude-code/sonnet`, `claude-code/claude-opus-5-5`) runs
the call through the Claude Code CLI (`claude -p`) on the machine's logged-in Claude account. The version's prompt
replaces Claude Code's own; no tools, settings, MCP servers or CLAUDE.md are loaded. Only the `effort` param is
accepted. Each call starts a CLI process (about 1–2 s), usage counts against the account's plan, and the cost shown is
the model's list price without cache discounts, not what a subscription bills.

Every request uses HTTP Basic with the caller's own database login, so Postgres enforces all permissions. Serve it
behind TLS.

**CLI** (`REGISTRY_URL` holds your own login): `push`, `get`, `evaluate [RUN_ID | --pending]` (for CI),
`report`, `promote`, `deploy`, `add-cases`, `export`/`import` (blind labelling as JSONL), `validate-judge`, `serve`.

## How a release works

1. `push` checks the contract, then saves the version and a pending eval run. The baseline is the version that is live now. The judge is the
   prod version of agent `<agent>.judge`, or `judge` if that doesn't exist.
2. `evaluate` runs the candidate and the baseline on every test case, 3 times each. Code checks the output schema
   and single-token fields (numbers, dates, IDs, labels). The judge grades the rest without knowing which version
   wrote the answer.
3. The release gate from DESIGN.md decides. A pass enables the version in dev. If the judge has not passed
   validation for this agent, a pass is only `advisory` and a person decides.
4. An approver promotes it to uat, then prod, with a reason.

**Contract versions.** Apps fetch by contract major, so every minor of a major must work for apps written against
an earlier one. Each push is compared with the latest version of the same agent and major:

| Push | Allowed when |
|------|--------------|
| Same minor | Schemas are unchanged: only the prompt, model or params differ |
| Higher minor | Input accepts everything it did; output allows nothing it didn't (new optional fields are fine, a new enum value or a dropped required field is not) |
| Lower minor | Never |
| New major | Always: anything may change |

A refused push lists each breaking change. Keywords the check can't reason about (`anyOf`, `$ref`, ...) must
stay unchanged within a major.

## Where this differs from DESIGN.md

- **`eval_run.outputs`**: raw outputs live in their own column, readable only by curators and the eval job, so
  hidden-case outputs don't leak to developers.
- **`annotation.output`**: stores the labelled output text, so validation can re-grade it.
- **Hidden cases**: row-level security keeps them from developers.
- **Hidden-set lift**: the hidden set gets the regression rules but not the lift rule. Otherwise a fix that
  touches no hidden case could never ship.
- **Judge validation**: grades with the full checker (code checks plus judge), since that is what decides
  releases. It needs at least 100 labelled outputs.
- **Cost**: compared in dollars per case, at LiteLLM's list price with no cache discount, so a version can switch
  models fairly. Billed cost depends on what is cached, which would favour the live version. Judge calls are not
  counted. If either model has no listed price (self-hosted, or called through a proxy), tokens are compared instead,
  and the check says so.
- **Contract compatibility**: DESIGN.md left it to developers; the registry now checks it on every push.

## Not built yet

- **Store connectors**: SQLAlchemy, Snowflake, Databricks, and the `prompt_registry.stores` entry point. Only
  Postgres exists.
- **Traffic weighting**: the blended figures are not weighted by production traffic.
- **Multi-agent end-to-end harness**: put end-to-end cases in their own stratum, and the existing per-group
  rules apply to them.

## Tests

`TEST_DATABASE_URL="postgresql://postgres@localhost/postgres" pytest` (needs a superuser login; each test creates
its own database).
