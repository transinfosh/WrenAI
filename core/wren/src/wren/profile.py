"""Profile management — load, save, list, switch, add, remove profiles.

Profiles may contain ``${VAR}`` references; those are resolved at
connection time (never at save time) by :func:`expand_profile_secrets`.
The stored YAML keeps the placeholders so ``wren profile debug`` never
prints an actual secret.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

_WREN_HOME = Path(os.environ.get("WREN_HOME", Path.home() / ".wren"))
_PROFILES_FILE = _WREN_HOME / "profiles.yml"
DotenvPath = str | os.PathLike[str]

# ``${VAR}`` / ``$VAR`` references in profile values are resolved from the
# environment. We restrict variable names to UPPER_SNAKE_CASE so lowercase
# curly-brace sequences are treated as malformed instead of silently expanding.
_SECRET_NAME_RE = re.compile(r"[_A-Z][_A-Z0-9]*\Z")


class MissingSecretError(ValueError):
    """Raised when a profile references an env var that isn't set."""


class _DotenvValue(str):
    """Marks values loaded from dotenv files for lazy indirect expansion."""


_env_loaded = False
_LOADED_DOTENV_VALUES: dict[str, str] = {}


def _normalize_dotenv_paths(
    dotenv_paths: DotenvPath | Iterable[DotenvPath] | None,
) -> list[Path] | None:
    if dotenv_paths is None:
        return None
    if isinstance(dotenv_paths, (str, os.PathLike)):
        raw_paths = [dotenv_paths]
    else:
        raw_paths = list(dotenv_paths)
    return [Path(path).expanduser() for path in raw_paths]


def _discover_dotenv_paths(
    *,
    wren_home: Path,
    cwd: Path | None = None,
    project_path: Path | None = None,
    include_cwd: bool = True,
) -> list[Path]:
    """Return dotenv candidates in the same precedence order as the CLI."""
    candidates: list[Path] = []
    if include_cwd:
        cwd = (cwd or Path.cwd()).resolve()
        cwd_env = cwd / ".env"
        if cwd_env.exists():
            candidates.append(cwd_env)

        # Find project root by looking for wren_project.yml; if different from
        # cwd, consider its .env as well.
        for parent in [cwd, *cwd.parents]:
            if (parent / "wren_project.yml").exists():
                project_env = parent / ".env"
                if project_env.exists() and project_env not in candidates:
                    candidates.append(project_env)
                break

    if project_path is not None:
        explicit_project_env = project_path.expanduser().resolve() / ".env"
        if explicit_project_env.exists() and explicit_project_env not in candidates:
            candidates.append(explicit_project_env)

    user_env = wren_home / ".env"
    if user_env.exists() and user_env not in candidates:
        candidates.append(user_env)

    return candidates


def _dotenv_values(paths: Iterable[Path]) -> dict[str, str]:
    try:
        from dotenv import dotenv_values  # noqa: PLC0415
    except ImportError:
        # python-dotenv ships with core wrenai; this branch is defensive
        # for broken installs. Profiles without ${VAR} still work fine.
        return {}

    values: dict[str, str] = {}
    for dotenv_path in paths:
        if not dotenv_path.exists():
            continue
        for key, value in dotenv_values(dotenv_path, interpolate=False).items():
            if key not in values and value is not None:
                values[key] = value
    return values


def _is_secret_name(name: str) -> bool:
    return bool(_SECRET_NAME_RE.fullmatch(name))


def _is_secret_name_start(char: str) -> bool:
    return char == "_" or "A" <= char <= "Z"


def _is_secret_name_char(char: str) -> bool:
    return char == "_" or char.isdigit() or "A" <= char <= "Z"


def _expand_dotenv_template_value(
    value: str,
    env: dict[str, str],
    *,
    stack: list[str],
) -> str:
    """Resolve ``${VAR}`` references inside a dotenv value.

    Dotenv indirection is deliberately narrower than profile expansion: only
    braced ``${VAR}`` references are templates. Other dollar sequences are
    treated as literal secret text.
    """
    output: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char != "$":
            output.append(char)
            index += 1
            continue

        if index + 1 < len(value) and value[index + 1] == "$":
            output.append("$$")
            index += 2
            continue

        if index + 1 < len(value) and value[index + 1] == "{":
            end = value.find("}", index + 2)
            if end == -1:
                output.append(value[index:])
                break
            name = value[index + 2 : end]
            if _is_secret_name(name):
                output.append(_expand_secret_name(name, env, stack, value))
            else:
                output.append(value[index : end + 1])
            index = end + 1
            continue

        output.append(char)
        index += 1

    return "".join(output)


def _wrap_dotenv_values(
    dotenv_values: Mapping[str, str],
) -> dict[str, str]:
    return {str(key): _DotenvValue(str(value)) for key, value in dotenv_values.items()}


def _merged_env(
    *,
    env: Mapping[str, str] | None,
    dotenv_paths: Iterable[Path],
) -> dict[str, str]:
    """Merge dotenv files and an explicit env mapping without global mutation."""
    explicit_env = (
        {
            str(key): value if isinstance(value, _DotenvValue) else str(value)
            for key, value in env.items()
        }
        if env is not None
        else {}
    )
    merged = _wrap_dotenv_values(_dotenv_values(dotenv_paths))
    merged.update(explicit_env)
    return merged


def _environ_with_loaded_dotenv_values() -> dict[str, str]:
    """Return os.environ with Wren-loaded dotenv values marked as lazy."""
    env: dict[str, str] = dict(os.environ)
    for key, value in _LOADED_DOTENV_VALUES.items():
        if os.environ.get(key) == value:
            env[key] = _DotenvValue(value)
    return env


def _ensure_env_loaded() -> None:
    """Merge ``.env`` files into ``os.environ`` exactly once per process.

    Order (first match wins per key; existing env vars are never overwritten):

    1. ``$CWD/.env`` — the typical agent flow drops the file here
    2. Walk up from ``$CWD`` to find the project root (``wren_project.yml``),
       load its ``.env`` if different from CWD
    3. ``~/.wren/.env`` — user-global fallback for operators with many
       projects sharing the same secret bundle

    ``python-dotenv`` handles CRLF / LF portably so the same file works on
    Windows, macOS, and Linux. Values a user exported in their shell still win,
    and dotenv values are loaded raw so indirect missing/cyclic references can
    be reported by the profile expansion pass instead of being collapsed to
    empty strings by python-dotenv interpolation.
    """
    global _env_loaded
    if _env_loaded:
        return
    _env_loaded = True

    load_dotenv_paths_into_environ(_discover_dotenv_paths(wren_home=_WREN_HOME))


def load_dotenv_paths_into_environ(dotenv_paths: Iterable[DotenvPath]) -> None:
    """Load dotenv files into ``os.environ`` without python-dotenv interpolation."""
    paths = [Path(path).expanduser() for path in dotenv_paths]
    for key, value in _dotenv_values(paths).items():
        if key not in os.environ:
            os.environ[key] = value
            _LOADED_DOTENV_VALUES[key] = value


def _load_dotenv_paths_into_environ(dotenv_paths: Iterable[DotenvPath]) -> None:
    """Compatibility wrapper for older internal callers."""
    load_dotenv_paths_into_environ(dotenv_paths)


def _reset_env_loaded_for_tests() -> None:
    """Clear the cached ``_env_loaded`` flag so tests can exercise discovery."""
    global _env_loaded
    _env_loaded = False
    _LOADED_DOTENV_VALUES.clear()


def _expand_string(value: str, env: dict[str, str]) -> str:
    """Resolve ``${VAR}`` references in a single string.

    Raises :class:`MissingSecretError` with a useful message when any
    referenced variable is not set.
    """
    normalized_env = {
        str(key): env_value if isinstance(env_value, _DotenvValue) else str(env_value)
        for key, env_value in env.items()
    }
    return _expand_string_inner(value, normalized_env, [])


def _expand_string_inner(
    value: str,
    env: dict[str, str],
    stack: list[str],
) -> str:
    output: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char != "$":
            output.append(char)
            index += 1
            continue

        if index + 1 < len(value) and value[index + 1] == "$":
            output.append("$")
            index += 2
            continue

        if index + 1 < len(value) and value[index + 1] == "{":
            end = value.find("}", index + 2)
            if end == -1:
                raise MissingSecretError(
                    f"Malformed reference in profile value {value!r}: "
                    "missing closing brace."
                )
            name = value[index + 2 : end]
            if not _is_secret_name(name):
                raise MissingSecretError(
                    f"Malformed reference in profile value {value!r}: "
                    f"invalid secret name {name!r}."
                )
            output.append(_expand_secret_name(name, env, stack, value))
            index = end + 1
            continue

        if index + 1 < len(value) and _is_secret_name_start(value[index + 1]):
            end = index + 2
            while end < len(value) and _is_secret_name_char(value[end]):
                end += 1
            name = value[index + 1 : end]
            output.append(_expand_secret_name(name, env, stack, value))
            index = end
            continue

        raise MissingSecretError(
            f"Malformed reference in profile value {value!r}: invalid '$' sequence."
        )

    return "".join(output)


def _expand_secret_name(
    name: str,
    env: dict[str, str],
    stack: list[str],
    source_value: str,
) -> str:
    if name not in env:
        raise MissingSecretError(
            f"Profile references ${{{name}}} but it is not set in the "
            "environment or any discovered .env file."
        )
    if name in stack:
        raise MissingSecretError(
            f"Circular profile secret reference while resolving {source_value!r}."
        )
    value = env[name]
    return _resolve_env_value(
        value,
        env,
        stack=[*stack, name] if isinstance(value, _DotenvValue) else stack,
        source_value=source_value,
    )


def _resolve_env_value(
    value: str,
    env: dict[str, str],
    *,
    stack: list[str],
    source_value: str,
) -> str:
    if isinstance(value, _DotenvValue):
        return _expand_dotenv_template_value(value, env, stack=stack)
    return str(value)


def resolve_env_var(env_var: str, env: Mapping[str, str]) -> str | None:
    """Resolve one variable from an expansion env mapping.

    ``ProfileStore.expansion_env()`` and internal dotenv merging keep dotenv
    values lazy so indirect references like ``TOKEN=${RAW_TOKEN}`` can be
    resolved with Wren's secret-expansion semantics. Runtime callers should use
    this helper instead of depending on private marker types.
    """
    normalized_env = {
        str(key): value if isinstance(value, _DotenvValue) else str(value)
        for key, value in env.items()
    }
    if env_var not in normalized_env:
        return None

    value = normalized_env[env_var]
    return _resolve_env_value(
        value,
        normalized_env,
        stack=[env_var],
        source_value=str(value),
    )


def expand_profile_secrets(
    profile: Any,
    *,
    env: Mapping[str, str] | None = None,
    dotenv_paths: DotenvPath | Iterable[DotenvPath] | None = None,
) -> Any:
    """Recursively resolve ``${VAR}`` references in a profile dict.

    Only string values are substituted; integers, booleans, lists, and
    nested dicts are preserved (lists and dicts are walked recursively so
    ``kwargs: {password: ${PG_PW}}`` works).  Use at connection time;
    never when writing profiles back to disk or printing debug output.

    When ``env`` or ``dotenv_paths`` is supplied, expansion uses only those
    explicit sources and never mutates ``os.environ``.  With no explicit
    sources, the legacy CLI behavior is preserved: discovered ``.env`` files
    are merged into ``os.environ`` once per process, then substitution reads
    from the process environment.
    """
    normalized_dotenv_paths = _normalize_dotenv_paths(dotenv_paths)
    if env is None and normalized_dotenv_paths is None:
        _ensure_env_loaded()
        return _expand_obj(profile, _environ_with_loaded_dotenv_values())
    return _expand_obj(
        profile,
        _merged_env(
            env=env or {},
            dotenv_paths=normalized_dotenv_paths or [],
        ),
    )


def _expand_obj(obj: Any, env: dict[str, str]) -> Any:
    if isinstance(obj, str):
        return _expand_string(obj, env)
    if isinstance(obj, dict):
        return {k: _expand_obj(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_obj(v, env) for v in obj]
    return obj


class ProfileStore:
    """File-backed Wren profile store with optional explicit env context.

    ``ProfileStore`` is intended for SDK and server-side callers that need to
    keep multiple Wren projects isolated in one Python process. Pass
    ``wren_home`` or ``profiles_file`` to isolate the profile source. Explicit
    ``env`` and ``dotenv_paths`` isolate only secret resolution and must be
    paired with an explicit profile source.
    """

    def __init__(
        self,
        *,
        wren_home: str | Path | None = None,
        profiles_file: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        dotenv_paths: DotenvPath | Iterable[DotenvPath] | None = None,
        include_process_env: bool | None = None,
    ) -> None:
        secret_source_supplied = env is not None or dotenv_paths is not None
        profile_source_supplied = wren_home is not None or profiles_file is not None
        if secret_source_supplied and not profile_source_supplied:
            raise ValueError(
                "env/dotenv_paths only define secret sources. For isolated profile "
                "resolution, also pass profiles_file or wren_home."
            )

        if profiles_file is not None:
            self.profiles_file = Path(profiles_file).expanduser()
            self.wren_home = (
                Path(wren_home).expanduser()
                if wren_home is not None
                else self.profiles_file.parent
            )
        else:
            self.wren_home = (
                Path(wren_home).expanduser()
                if wren_home is not None
                else Path(
                    os.environ.get("WREN_HOME", Path.home() / ".wren")
                ).expanduser()
            )
            self.profiles_file = self.wren_home / "profiles.yml"

        self._env = dict(env) if env is not None else None
        self._dotenv_paths = _normalize_dotenv_paths(dotenv_paths)
        self._include_process_env = (
            include_process_env
            if include_process_env is not None
            else (
                wren_home is None
                and profiles_file is None
                and env is None
                and dotenv_paths is None
            )
        )

    def _load_raw(self) -> dict:
        """Load profiles.yml, returning empty structure if missing.

        Raises ValueError on malformed content so callers get a deterministic
        error instead of an AttributeError deep inside library code.
        """
        if not self.profiles_file.exists():
            return {"active": None, "profiles": {}}
        try:
            data = yaml.safe_load(self.profiles_file.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(
                f"profiles.yml is not valid YAML: {exc}\n"
                f"Fix or remove {self.profiles_file} and try again."
            ) from exc
        if data is None:
            return {"active": None, "profiles": {}}
        if not isinstance(data, dict):
            raise ValueError(
                "profiles.yml must contain a YAML mapping; "
                f"got {type(data).__name__}.\n"
                f"Fix or remove {self.profiles_file} and try again."
            )
        profiles = data.get("profiles", {})
        if not isinstance(profiles, dict):
            raise ValueError(
                "profiles.yml: 'profiles' must be a mapping; "
                f"got {type(profiles).__name__}.\n"
                f"Fix or remove {self.profiles_file} and try again."
            )
        active = data.get("active")
        if active is not None and not isinstance(active, str):
            raise ValueError(
                "profiles.yml: 'active' must be a string or null; "
                f"got {type(active).__name__}.\n"
                f"Fix or remove {self.profiles_file} and try again."
            )
        return data

    def _save_raw(self, data: dict) -> None:
        """Write profiles.yml atomically with 0600 permissions."""
        self.profiles_file.parent.mkdir(parents=True, exist_ok=True)
        payload = yaml.dump(
            data, default_flow_style=False, sort_keys=False, allow_unicode=True
        )
        # Write to a temp file in the same directory then atomically replace.
        fd, tmp_path = tempfile.mkstemp(
            dir=self.profiles_file.parent,
            suffix=".yml.tmp",
        )
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_path, self.profiles_file)
        except Exception:
            os.unlink(tmp_path)
            raise
        os.chmod(self.profiles_file, 0o600)

    def list_profiles(self) -> dict[str, dict]:
        """Return {name: profile_dict} for all profiles."""
        return self._load_raw().get("profiles", {})

    def get_active_name(self) -> str | None:
        """Return the name of the currently active profile, or None."""
        return self._load_raw().get("active")

    def get_active_profile(self) -> tuple[str | None, dict]:
        """Return (name, profile_dict) for the active profile. ({} if none set)."""
        data = self._load_raw()
        name = data.get("active")
        if name is None:
            return None, {}
        profiles = data.get("profiles", {})
        return name, dict(profiles.get(name, {}))

    def get_profile(self, name: str) -> dict | None:
        """Return a named profile copy, or None if it does not exist."""
        profile = self.list_profiles().get(name)
        return dict(profile) if profile is not None else None

    def resolve_profile_for_project(
        self, project_path: Path
    ) -> tuple[str | None, dict]:
        """Resolve the connection profile for a given project.

        Resolution order:
          1. ``profile:`` field in ``<project>/wren_project.yml`` (if non-empty)
          2. Active profile in this store
        """
        project_yml = project_path / "wren_project.yml"
        pinned_name: str | None = None
        if project_yml.exists():
            try:
                config = yaml.safe_load(project_yml.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as exc:
                # Fail loudly: a malformed project file shouldn't silently fall
                # back to the active profile — that risks running against the
                # wrong database.
                raise SystemExit(
                    f"Error: invalid YAML in {project_yml}: {exc}\n"
                    "  Fix the file or run `wren context init --force` to "
                    "rescaffold."
                ) from exc
            if isinstance(config, dict):
                value = config.get("profile")
                if isinstance(value, str) and value.strip():
                    pinned_name = value.strip()

        if pinned_name is None:
            return self.get_active_profile()

        data = self._load_raw()
        profiles = data.get("profiles", {})
        if pinned_name not in profiles:
            available = ", ".join(sorted(profiles)) or "(none)"
            raise SystemExit(
                f"Error: project pins profile '{pinned_name}' but it doesn't exist "
                f"in {self.profiles_file}.\n"
                f"Available profiles: {available}.\n"
                "Run `wren context set-profile <name>` to rebind, or "
                f"`wren profile add {pinned_name}` to recreate the missing profile."
            )
        return pinned_name, dict(profiles[pinned_name])

    def add_profile(self, name: str, profile: dict, *, activate: bool = False) -> None:
        """Add or overwrite a named profile."""
        data = self._load_raw()
        data.setdefault("profiles", {})[name] = profile
        if activate or data.get("active") is None:
            data["active"] = name
        self._save_raw(data)

    def remove_profile(self, name: str) -> bool:
        """Remove a profile. Returns True if found. Clears active if needed."""
        data = self._load_raw()
        profiles = data.get("profiles", {})
        if name not in profiles:
            return False
        del profiles[name]
        if data.get("active") == name:
            data["active"] = next(iter(profiles), None)
        self._save_raw(data)
        return True

    def switch_profile(self, name: str) -> bool:
        """Set the active profile. Returns False if name not found."""
        data = self._load_raw()
        if name not in data.get("profiles", {}):
            return False
        data["active"] = name
        self._save_raw(data)
        return True

    def expansion_env(self, *, project_path: Path | None = None) -> dict[str, str]:
        """Return the env mapping used for secret expansion by this store."""
        dotenv_paths: list[Path] = []
        if self._dotenv_paths is not None:
            dotenv_paths.extend(self._dotenv_paths)
        dotenv_paths.extend(
            _discover_dotenv_paths(
                wren_home=self.wren_home,
                project_path=project_path,
                include_cwd=self._include_process_env,
            )
        )

        env: dict[str, str] = {}
        if self._include_process_env:
            env.update(_environ_with_loaded_dotenv_values())
        if self._env is not None:
            env.update({str(key): str(value) for key, value in self._env.items()})
        return _merged_env(
            env=env,
            dotenv_paths=dotenv_paths,
        )

    def expand_profile_secrets(
        self,
        profile: Any,
        *,
        project_path: Path | None = None,
    ) -> Any:
        """Resolve ``${VAR}`` references using this store's env context."""
        return _expand_obj(profile, self.expansion_env(project_path=project_path))

    def resolve_connection(
        self,
        explicit_datasource: str | None,
        explicit_conn_info: str | None,
        explicit_conn_file: str | None,
    ) -> tuple[str | None, dict]:
        """Resolve datasource + connection_info from explicit flags or active profile."""
        if explicit_datasource or explicit_conn_info or explicit_conn_file:
            return explicit_datasource, {}

        name, profile = self.get_active_profile()
        if profile:
            ds = profile.pop("datasource", None)
            return ds, profile

        return None, {}

    def debug_profile(self, name: str | None = None) -> dict[str, Any]:
        """Return diagnostic info for a profile (or the active one).

        Masks sensitive fields (password, credentials, secret, token).
        """
        if name is None:
            name = self.get_active_name()
        if name is None:
            return {"error": "no active profile"}
        data = self._load_raw()
        profile = data.get("profiles", {}).get(name)
        if profile is None:
            return {"error": f"profile '{name}' not found"}

        _SENSITIVE = {
            "password",
            "credentials",
            "secret",
            "token",
            "private_key",
            "access_key",
            "key_id",
            "client_id",
            "bucket",
            "endpoint",
            "staging_dir",
            "hostname",
            "http_path",
            "role_arn",
        }
        masked = {}
        for k, v in profile.items():
            if k.lower() in _SENSITIVE or any(s in k.lower() for s in _SENSITIVE):
                masked[k] = "***"
            else:
                masked[k] = v
        return {"name": name, "active": data.get("active") == name, "config": masked}


def _default_store() -> ProfileStore:
    return ProfileStore(
        wren_home=_WREN_HOME,
        profiles_file=_PROFILES_FILE,
        include_process_env=True,
    )


def _load_raw() -> dict:
    """Load profiles.yml from the default store."""
    return _default_store()._load_raw()


def _save_raw(data: dict) -> None:
    """Write profiles.yml to the default store."""
    _default_store()._save_raw(data)


def list_profiles() -> dict[str, dict]:
    """Return {name: profile_dict} for all profiles."""
    return _default_store().list_profiles()


def get_active_name() -> str | None:
    """Return the name of the currently active profile, or None."""
    return _default_store().get_active_name()


def get_active_profile() -> tuple[str | None, dict]:
    """Return (name, profile_dict) for the active profile. ({} if none set)."""
    return _default_store().get_active_profile()


def resolve_profile_for_project(project_path: Path) -> tuple[str | None, dict]:
    """Resolve the connection profile for a given project.

    Resolution order:
      1. ``profile:`` field in ``<project>/wren_project.yml`` (if non-empty)
      2. Global active profile in ``~/.wren/profiles.yml``

    Returns ``(name, profile_dict)``. Returns ``(None, {})`` if neither a
    project pin nor a global active profile is set.

    Raises ``SystemExit`` when the project pins a profile name that does not
    exist in profiles.yml — fail loudly because the user explicitly bound
    a profile that's no longer there.
    """
    return _default_store().resolve_profile_for_project(project_path)


def add_profile(name: str, profile: dict, *, activate: bool = False) -> None:
    """Add or overwrite a named profile."""
    _default_store().add_profile(name, profile, activate=activate)


def remove_profile(name: str) -> bool:
    """Remove a profile. Returns True if found. Clears active if it was this profile."""
    return _default_store().remove_profile(name)


def switch_profile(name: str) -> bool:
    """Set the active profile. Returns False if name not found."""
    return _default_store().switch_profile(name)


def resolve_connection(
    explicit_datasource: str | None,
    explicit_conn_info: str | None,
    explicit_conn_file: str | None,
) -> tuple[str | None, dict]:
    """Resolve datasource + connection_info from explicit flags or active profile.

    Priority: explicit flags > active profile.
    Legacy ~/.wren/connection_info.json fallback is handled separately by
    cli._load_conn() and is not performed here.
    Returns (datasource_str_or_None, connection_dict).
    """
    if explicit_datasource or explicit_conn_info or explicit_conn_file:
        return explicit_datasource, {}

    return _default_store().resolve_connection(
        explicit_datasource,
        explicit_conn_info,
        explicit_conn_file,
    )


def debug_profile(name: str | None = None) -> dict[str, Any]:
    """Return diagnostic info for a profile (or the active one).

    Masks sensitive fields (password, credentials, secret, token).
    """
    return _default_store().debug_profile(name)
