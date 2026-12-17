# Common Registry: design notes

A library and CLI to store, version, evaluate and release agent prompts with their input/output contracts. It is not a hosted service: it runs on the database, CI, model gateway and approvals a team already has.

Nothing is built yet. Thresholds below are proposed starting points.

## Scope

- **In:** store, version, evaluate, release.
- **Out, owned by developers:** writing and improving prompts, contract compatibility, production monitoring.

"Prompt boosting" here means iterative refinement: one live prompt, and a candidate replaces it only if it fixes something without breaking what already works.

## Existing tools considered

| Tool | What it gives | Why not enough on its own |
| --- | --- | --- |
| Langfuse | Versions, labels, webhooks, dataset experiments | A service to host; you still write the gate |
| MLflow Prompt Registry | Versions, aliases, output schema, webhooks | You still write the gate |
| LangSmith, Braintrust | Versions and experiment comparison | Separate platform |
| BAML, Dotprompt | Typed prompt contracts in code | Lives in the repo |

## Architecture

```mermaid
flowchart TD
    D[Developers] --> P
    A[Approvers] --> P
    X[Agent apps] -->|get_prompt| P
    subgraph P[Library and CLI]
        C[push / evaluate / promote / report] --> R[Registry]
        C --> E[Eval runner] --> J[Judge] --> G[Release gate]
    end
    P --> S[Store connector] --> DB[(Team database)]
    P --> M[Model connector] --> GW[Model gateway]
    CI[CI or scheduler] -->|runs| P
```

## Release flow

1. A developer pushes a prompt with its contract. The version and a `pending` eval run are saved together.
2. The job runs live and candidate versions on the test set, several times each.
3. Code checks schema, numbers, dates and IDs. An LLM judge handles the rest.
4. A pass enables the version in dev. A fail returns the broken cases to the author.
5. A user enables it in UAT, then prod, and records why.

## Data model (Postgres)

```sql
create table prompt_version (          -- only deployments ever changes; the judge lives here too
  id bigserial primary key,
  agent text not null,
  contract_major int not null,
  contract_minor int not null,
  prompt text not null,
  input_schema jsonb not null,
  output_schema jsonb not null,
  model text not null,
  params jsonb not null,
  tools jsonb not null default '[]',
  retrieval jsonb not null default '{}',
  deployments jsonb not null default '{}',
  author text not null,
  created_at timestamptz not null default now()
);
-- {"prod": {"enabled": true, "history": [{"enabled": true, "by": "...", "at": "...", "why": "...", "meta": {}}]}}

create unique index one_dev  on prompt_version (agent, contract_major) where deployments @> '{"dev":{"enabled":true}}';
create unique index one_uat  on prompt_version (agent, contract_major) where deployments @> '{"uat":{"enabled":true}}';
create unique index one_prod on prompt_version (agent, contract_major) where deployments @> '{"prod":{"enabled":true}}';

create function set_deployment(p_id bigint, p_env text, p_on boolean, p_why text, p_meta jsonb default '{}')
returns void language plpgsql security definer set search_path = public as $$
begin
  if p_env not in ('dev','uat','prod') then raise exception 'unknown env'; end if;
  if not (pg_has_role(session_user, 'approver', 'member')
          or (p_env = 'dev' and pg_has_role(session_user, 'eval_job', 'member'))) then
    raise exception 'not allowed';
  end if;
  update prompt_version set deployments = jsonb_set(deployments, array[p_env], jsonb_build_object(
    'enabled', p_on,
    'history', coalesce(deployments -> p_env -> 'history', '[]') || jsonb_build_object(
      'enabled', p_on, 'by', session_user, 'at', now(), 'why', p_why, 'meta', p_meta)))
  where id = p_id;
end $$;
revoke execute on function set_deployment from public;
grant execute on function set_deployment to eval_job, approver;

create table test_case (
  id bigserial primary key,
  agent text not null,
  stratum text not null,
  input jsonb not null,
  ground_truth jsonb not null,
  critical boolean not null default false,
  hidden boolean not null default false,
  created_at timestamptz not null default now()
);
create table eval_run (
  id bigserial primary key,
  version_id bigint not null references prompt_version,
  baseline_id bigint references prompt_version,
  judge_id bigint references prompt_version,
  case_ids bigint[] not null default '{}',
  status text not null default 'pending',
  results jsonb
);
create table annotation (
  id bigserial primary key,
  case_id bigint not null references test_case,
  output_hash text not null,
  labeller text not null,
  severity text not null,
  claims jsonb,
  at timestamptz not null default now()
);
```

Switch versions by disabling the old one, then enabling the new one, in one transaction. Each person needs their own database login, or history shows a shared account.

## Connectors

```python
class Store(Protocol):
    def add_version(self, version: dict) -> int: ...
    def get_version(self, version_id: int) -> dict: ...
    def find_live(self, agent: str, contract_major: int, env: str) -> dict | None: ...
    def set_deployment(self, version_id: int, env: str, on: bool, why: str, meta: dict) -> None: ...
    def load_cases(self, agent: str) -> list[dict]: ...
    def save_run(self, run: dict) -> int: ...
    def save_annotation(self, annotation: dict) -> None: ...
```

Planned: `sqlalchemy`, `postgres`, `snowflake`, `databricks`. Users add their own through the `prompt_registry.stores` entry point. All connectors must pass one shared test suite.

Snowflake standard tables and Databricks do not enforce uniqueness, so the library must. Prefer a transactional database for versions and deployments. `get_prompt` caches the last good version.

## Evaluation

The judge compares each answer with ground truth, blind to which version wrote it, and returns `matched`, `missing`, `extra`, `contradicted`, `severity` and `reason`.

- Precision = matched / (matched + extra + contradicted)
- Recall = matched / (matched + missing)
- Labelled-class tasks also report accuracy and macro precision, recall and F1.
- Reports show each data group and the blended total, with case count, fixed, broke and new critical.
- Weight the blended figure by production traffic if the test set oversamples.

| Severity | Meaning |
| --- | --- |
| critical | Could cause a wrong decision or action |
| major | Key information missing or wrong |
| minor | Small omission or extra detail |
| none | Wording only |

### Release gate

| Check | To pass |
| --- | --- |
| Output schema | No invalid runs |
| New critical failures | None |
| Major failures | No increase in any group |
| Previously passing critical cases | All still pass |
| Other previously passing cases | At most 2% break |
| Lift | At least one failing case now passes |
| Hidden cases (about 30%) | Same rules |
| Cost and latency | At most 20% above live |
| Multi-agent end-to-end set | No new serious failure |

### Judge validation

Humans label 100 to 200 cases without seeing the judge's verdicts, with an overlap labelled twice.

| Check | To pass |
| --- | --- |
| Critical cases marked minor or none | Zero on the hidden set |
| Recall on critical and major | At least 95% |
| Precision on critical and major | At least 80% |
| Weighted kappa | At least 0.7, or close to human-to-human |
| Same verdict across 3 runs | At least 95% |

A missed critical case makes the judge advisory only. Re-validate and re-score the baseline when the judge prompt or model changes. Ongoing: audit critical flags, flipped cases and a sample of passes.

## Build order

1. Store, version record, `get_prompt`.
2. Test set, evaluation job, code checks, report, dev enablement.
3. Judge, annotation, judge validation.
4. End-to-end tests, cost and latency gates.

## Known gaps and open questions

- No UI. Labelling needs `export` and `import` commands.
- Contract versions are checked on push: a minor must not break apps on an earlier minor of its major.
- Restrict CI logs and traces, which can leak prompts.
- Who keeps ground truth current? What counts as critical? Which judge model? Who approves prod?
