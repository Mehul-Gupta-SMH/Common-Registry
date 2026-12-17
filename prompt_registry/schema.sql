-- Schema from DESIGN.md. Run roles.sql first (as an admin). Nobody gets UPDATE on
-- prompt_version: deployments change only through set_deployment.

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
  if not found then raise exception 'no version %', p_id; end if;
end $$;
revoke execute on function set_deployment from public;
grant execute on function set_deployment to eval_job, approver, developer;  -- the function itself checks roles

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
  status text not null default 'pending',  -- pending, passed, failed, advisory, error, validation
  results jsonb,
  outputs jsonb                           -- not in DESIGN.md: raw outputs incl. hidden cases, curators only
);
create table annotation (
  id bigserial primary key,
  case_id bigint not null references test_case,
  output_hash text not null,
  output jsonb not null,                  -- not in DESIGN.md: needed to re-judge during judge validation
  labeller text not null default session_user,
  severity text not null check (severity in ('critical','major','minor','none')),
  claims jsonb,
  at timestamptz not null default now()
);

-- hidden cases: developers can neither read them nor add them; curators own ground truth
alter table test_case enable row level security;
create policy dev_read on test_case for select to developer using (not hidden);
create policy dev_add on test_case for insert to developer with check (not hidden);
create policy full_read on test_case for select to curator, eval_job using (true);
create policy curator_add on test_case for insert to curator with check (true);

grant select on prompt_version, test_case to developer, curator, eval_job;
grant insert on prompt_version to developer;
grant insert on test_case to developer, curator;
grant select (id, version_id, baseline_id, judge_id, case_ids, status, results) on eval_run to developer;
-- column grant: a developer's run is always pending
grant insert (version_id, baseline_id, judge_id, case_ids) on eval_run to developer;
grant select on eval_run to curator;
grant select, insert, update on eval_run to eval_job;  -- only the eval job records results
grant select on annotation to curator, eval_job;
-- column grant: a label always carries its real author (labeller defaults to session_user)
grant insert (case_id, output_hash, output, severity, claims) on annotation to curator;
grant usage on all sequences in schema public to developer, curator, eval_job;
