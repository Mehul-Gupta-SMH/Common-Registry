from .contract import models as contract_models
from .store import PostgresStore, Store

_last_good: dict[tuple, dict] = {}


def get_prompt(store: Store, agent: str, contract_major: int, env: str = "prod") -> dict:
    """Live version for agent/contract/env. If the store fails, serve the last good version seen by this process."""
    key = (agent, contract_major, env)
    try:
        version = store.find_live(agent, contract_major, env)
    except Exception:
        if key in _last_good:
            return _last_good[key]
        raise
    if version is None:  # a real answer (nothing enabled), so never serve a stale copy for it
        _last_good.pop(key, None)
        raise LookupError(f"no live version for {agent} v{contract_major} in {env}")
    _last_good[key] = version
    return version


__all__ = ["PostgresStore", "Store", "contract_models", "get_prompt"]
