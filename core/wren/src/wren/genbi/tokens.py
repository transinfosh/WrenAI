"""Provider token discovery — env var → .env files → caller prompts.

Copies the Vercel agent-skill pattern. The token is NEVER accepted as a
``--token`` CLI flag (it would leak into shell history / process lists);
callers export it into the request context instead.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wren.profile import DotenvPath, ProfileStore


def _resolve_from_expansion_env(
    env_var: str, expansion_env: Mapping[str, str]
) -> str | None:
    from wren.profile import resolve_env_var  # noqa: PLC0415

    value = resolve_env_var(env_var, expansion_env)
    if not value:
        return None
    return value


def resolve_env_value_for_project(
    env_var: str,
    project_path: Path,
    *,
    env: Mapping[str, str] | None = None,
    dotenv_paths: DotenvPath | Iterable[DotenvPath] | None = None,
    profile_store: ProfileStore | None = None,
) -> str | None:
    """3-tier lookup: process env → merged .env files → project .env.

    Returns None when absent — the caller decides whether to prompt.

    When ``env``, ``dotenv_paths``, or ``profile_store`` is supplied, token
    lookup uses that explicit context and does not mutate ``os.environ``.
    """
    project_path = Path(project_path)

    if profile_store is not None:
        return _resolve_from_expansion_env(
            env_var,
            profile_store.expansion_env(project_path=project_path),
        )

    if env is not None or dotenv_paths is not None:
        from wren.profile import (  # noqa: PLC0415
            _merged_env,
            _normalize_dotenv_paths,
        )

        return _resolve_from_expansion_env(
            env_var,
            _merged_env(
                env=env or {},
                dotenv_paths=_normalize_dotenv_paths(dotenv_paths) or [],
            ),
        )

    # 1 + 2. Shell-exported environment wins; Wren-loaded dotenv values stay
    # lazy so indirect references are resolved only for the requested variable.
    from wren.profile import (  # noqa: PLC0415
        _ensure_env_loaded,
        _environ_with_loaded_dotenv_values,
        _merged_env,
        resolve_env_var,
    )

    _ensure_env_loaded()
    if value := resolve_env_var(env_var, _environ_with_loaded_dotenv_values()):
        return value

    # 3. The explicit project dir's .env — covers --path projects outside cwd.
    project_env = project_path / ".env"
    if project_env.exists():
        if value := resolve_env_var(
            env_var,
            _merged_env(
                env=_environ_with_loaded_dotenv_values(),
                dotenv_paths=[project_env],
            ),
        ):
            return value

    return None


def resolve_token(
    env_var: str,
    project_path: Path,
    *,
    env: Mapping[str, str] | None = None,
    dotenv_paths: DotenvPath | Iterable[DotenvPath] | None = None,
    profile_store: ProfileStore | None = None,
) -> str | None:
    """Resolve a provider token variable without accepting token CLI flags."""
    return resolve_env_value_for_project(
        env_var,
        project_path,
        env=env,
        dotenv_paths=dotenv_paths,
        profile_store=profile_store,
    )
