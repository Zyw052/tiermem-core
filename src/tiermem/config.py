"""Runtime configuration for tiermem-core.

Precedence: explicit args / data/settings.json (runtime UI edits) < environment.

Secrets are only read from environment or the git-ignored data directory; the
repository never contains keys, tokens, or databases.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

_TRUTHY = {"1", "true", "yes", "on"}

RUNTIME_KEYS = (
    "embed_base_url",
    "embed_api_key",
    "embed_model",
    "embed_dim",
    "embed_timeout",
    "half_life_days",
    "default_scope",
    "default_project",
    "default_agent",
    "consolidate_enabled",
    "consolidate_every_n_turns",
    "llm_base_url",
    "llm_model",
    "llm_api_key",
)


def _bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in _TRUTHY


def _int(value: Any, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def _scope(value: Any, default: str = "agent") -> str:
    text = str(value or "").strip().lower()
    return text if text in {"global", "project", "agent"} else default


def _parse_tokens(raw: str) -> dict[str, dict[str, str]]:
    """Parse ``token:tenant[:project[:agent[:user]]],...``."""
    out: dict[str, dict[str, str]] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        token = parts[0].strip()
        if not token:
            continue
        tenant = parts[1].strip() if len(parts) > 1 and parts[1].strip() else "default"
        project = parts[2].strip() if len(parts) > 2 else ""
        agent = parts[3].strip() if len(parts) > 3 else ""
        user = parts[4].strip() if len(parts) > 4 else ""
        out[token] = {
            "tenant": tenant,
            "project": project,
            "agent": agent,
            "user": user,
        }
    return out


@dataclass
class Config:
    root: Path
    data_dir: Path
    db_path: Path
    settings_path: Path
    host: str = "127.0.0.1"
    port: int = 8765
    default_tenant: str = "default"
    default_scope: str = "agent"
    default_project: str = "default"
    default_agent: str = "default"
    allow_localhost: bool = True
    tokens: dict[str, dict[str, str]] = field(default_factory=dict)
    embed_base_url: str = ""
    embed_api_key: str = ""
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    embed_timeout: float = 20.0
    half_life_days: float = 30.0
    consolidate_enabled: bool = False
    consolidate_every_n_turns: int = 25
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        root: str | os.PathLike[str] | None = None,
        data_dir: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> "Config":
        env = os.environ if env is None else env
        root_p = Path(root).resolve() if root else Path(__file__).resolve().parents[2]
        data_p = Path(data_dir).resolve() if data_dir else Path(
            env.get("TIERMEM_DATA_DIR", str(root_p / "data"))
        ).resolve()
        db_p = Path(env.get("TIERMEM_DB_PATH", str(data_p / "tiermem.db"))).resolve()
        settings_p = data_p / "settings.json"

        saved: dict[str, Any] = {}
        try:
            if settings_p.is_file():
                loaded = json.loads(settings_p.read_text("utf-8"))
                if isinstance(loaded, dict):
                    saved = loaded
        except (OSError, ValueError):
            saved = {}

        def pick(key: str, env_key: str, default: Any) -> Any:
            if env_key in env and str(env[env_key]).strip() != "":
                return env[env_key]
            if key in saved and saved[key] not in (None, ""):
                return saved[key]
            return default

        return cls(
            root=root_p,
            data_dir=data_p,
            db_path=db_p,
            settings_path=settings_p,
            host=str(env.get("TIERMEM_HOST", "127.0.0.1")),
            port=_int(env.get("TIERMEM_PORT"), 8765),
            default_tenant=str(env.get("TIERMEM_DEFAULT_TENANT", "default")),
            default_scope=_scope(
                pick("default_scope", "TIERMEM_DEFAULT_SCOPE", "agent")
            ),
            default_project=str(pick("default_project", "TIERMEM_DEFAULT_PROJECT", "default")),
            default_agent=str(pick("default_agent", "TIERMEM_DEFAULT_AGENT", "default")),
            allow_localhost=_bool(env.get("TIERMEM_ALLOW_LOCALHOST"), True),
            tokens=_parse_tokens(
                env.get("TIERMEM_TOKENS", "")
                or (
                    f"{env.get('TIERMEM_TOKEN')}:{env.get('TIERMEM_DEFAULT_TENANT', 'default')}"
                    if env.get("TIERMEM_TOKEN")
                    else ""
                )
            ),
            embed_base_url=str(pick("embed_base_url", "TIERMEM_EMBED_BASE_URL", "")),
            embed_api_key=str(pick("embed_api_key", "TIERMEM_EMBED_API_KEY", "")),
            embed_model=str(pick("embed_model", "TIERMEM_EMBED_MODEL", "BAAI/bge-m3")),
            embed_dim=_int(pick("embed_dim", "TIERMEM_EMBED_DIM", 1024), 1024),
            embed_timeout=_float(pick("embed_timeout", "TIERMEM_EMBED_TIMEOUT", 20.0), 20.0),
            half_life_days=_float(
                pick("half_life_days", "TIERMEM_HALF_LIFE_DAYS", 30.0), 30.0
            ),
            consolidate_enabled=_bool(
                pick(
                    "consolidate_enabled",
                    "TIERMEM_CONSOLIDATE_ENABLED",
                    False,
                ),
                False,
            ),
            consolidate_every_n_turns=_clamp(
                _int(
                    pick(
                        "consolidate_every_n_turns",
                        "TIERMEM_CONSOLIDATE_EVERY_N_TURNS",
                        25,
                    ),
                    25,
                ),
                5,
                200,
            ),
            llm_base_url=str(pick("llm_base_url", "TIERMEM_LLM_BASE_URL", "")),
            llm_model=str(pick("llm_model", "TIERMEM_LLM_MODEL", "")),
            llm_api_key=str(pick("llm_api_key", "TIERMEM_LLM_API_KEY", "")),
        )

    # --------------------------------------------------------------- runtime
    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def public(self) -> dict[str, Any]:
        """Non-secret view for the Web UI / REST."""
        return {
            "db_path": str(self.db_path),
            "default_tenant": self.default_tenant,
            "default_scope": self.default_scope,
            "default_project": self.default_project,
            "default_agent": self.default_agent,
            "allow_localhost": self.allow_localhost,
            "token_count": len(self.tokens),
            "embedding": {
                "enabled": bool(self.embed_base_url),
                "base_url": self.embed_base_url,
                "model": self.embed_model,
                "dim": self.embed_dim,
                "timeout": self.embed_timeout,
                "has_key": bool(self.embed_api_key),
            },
            "half_life_days": self.half_life_days,
            "consolidator": {
                "enabled": self.consolidate_enabled,
                "every_n_turns": self.consolidate_every_n_turns,
                "llm_base_url": self.llm_base_url,
                "llm_model": self.llm_model,
                "has_llm_key": bool(self.llm_api_key),
            },
        }

    def save_runtime(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Persist a whitelisted subset of runtime settings to data/settings.json."""
        current: dict[str, Any] = {}
        try:
            if self.settings_path.is_file():
                loaded = json.loads(self.settings_path.read_text("utf-8"))
                if isinstance(loaded, dict):
                    current = loaded
        except (OSError, ValueError):
            current = {}
        for key in RUNTIME_KEYS:
            if key not in updates or updates[key] is None:
                continue
            value = updates[key]
            if key in ("embed_dim",):
                value = _int(value, self.embed_dim)
            elif key == "consolidate_every_n_turns":
                value = _clamp(_int(value, self.consolidate_every_n_turns), 5, 200)
            elif key == "consolidate_enabled":
                value = _bool(value, self.consolidate_enabled)
            elif key in ("embed_timeout", "half_life_days"):
                value = _float(value, getattr(self, key))
            elif key == "default_scope":
                value = _scope(value, self.default_scope)
            else:
                value = str(value)
            current[key] = value
            setattr(self, key, value)
        self.ensure_dirs()
        tmp = self.settings_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2), "utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.settings_path)
        return self.public()

    def replace(self, **changes: Any) -> "Config":
        return replace(self, **changes)
