# Common-Registry
Prompt and contract registry. See [DESIGN.md](DESIGN.md). Step 1 (store, version record, `get_prompt`) is built.

```python
from prompt_registry import PostgresStore, get_prompt

store = PostgresStore("postgresql://alice@db/registry")   # apply prompt_registry/schema.sql first
vid = store.add_version({...})                             # columns of prompt_version
with store.transaction():                                  # switch live version atomically
    store.set_deployment(old_id, "prod", False, "replaced")
    store.set_deployment(vid, "prod", True, "fixes case 42")
version = get_prompt(store, "triage", contract_major=1, env="prod")
```

Tests: `TEST_DATABASE_URL="postgresql://postgres@localhost/postgres" pytest` (needs a superuser login; creates roles `approver`, `eval_job`, `alice`, `ci`).
