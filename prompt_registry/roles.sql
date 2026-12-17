-- Run once as an admin before schema.sql. Then give each person their own login, e.g.
--   create role alice login password '...' in role approver;
do $$ begin
  if not exists (select from pg_roles where rolname = 'developer') then create role developer; end if;
  if not exists (select from pg_roles where rolname = 'approver') then create role approver; end if;
  if not exists (select from pg_roles where rolname = 'curator') then create role curator; end if;   -- ground truth, hidden cases, labels
  if not exists (select from pg_roles where rolname = 'eval_job') then create role eval_job; end if;
end $$;
grant developer to approver;  -- outside the block so it also fixes roles created earlier
