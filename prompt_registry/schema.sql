-- Step 1 schema, from DESIGN.md. Needs roles eval_job and approver to exist.
-- Grant table access (select/insert) to developer roles yourself; never grant update:
-- deployments change only through set_deployment.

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
grant execute on function set_deployment to eval_job, approver;
