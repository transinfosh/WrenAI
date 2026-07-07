"""Unit tests for ``wren.profile.expand_profile_secrets`` and ``.env`` discovery.

The loader is cross-platform by construction — python-dotenv normalises
line endings, ``pathlib`` handles the path separator, and
the custom expansion parser does substitution purely in Python.  Tests run
the same on Windows, macOS, and Linux.
"""

from __future__ import annotations

import os

import pytest

from wren import profile as profile_mod
from wren.profile import (
    MissingSecretError,
    _reset_env_loaded_for_tests,
    expand_profile_secrets,
    load_dotenv_paths_into_environ,
    resolve_env_var,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset_dotenv_cache():
    """Force ``.env`` re-discovery between tests."""
    _reset_env_loaded_for_tests()
    yield
    _reset_env_loaded_for_tests()


# ── Basic substitution ──────────────────────────────────────────────────────


def test_plain_string_unchanged():
    # No ${...} → passes through untouched.
    assert expand_profile_secrets({"password": "plain-text"}) == {
        "password": "plain-text"
    }


def test_expands_simple_var(monkeypatch):
    monkeypatch.setenv("PG_PASSWORD", "s3cr3t")
    assert expand_profile_secrets({"password": "${PG_PASSWORD}"}) == {
        "password": "s3cr3t"
    }


def test_process_env_secret_with_escaped_dollar_is_literal(monkeypatch):
    monkeypatch.setenv("PG_PASSWORD", "pa$$word")
    assert expand_profile_secrets({"password": "${PG_PASSWORD}"}) == {
        "password": "pa$$word"
    }


def test_process_env_secret_with_single_dollar_is_literal(monkeypatch):
    monkeypatch.setenv("PG_PASSWORD", "pa$word")
    assert expand_profile_secrets({"password": "${PG_PASSWORD}"}) == {
        "password": "pa$word"
    }


def test_explicit_env_mapping_is_used_without_global_loader(monkeypatch):
    monkeypatch.setenv("PG_PASSWORD", "from-process")
    monkeypatch.setattr(
        profile_mod,
        "_ensure_env_loaded",
        lambda: pytest.fail("explicit env should not load global dotenv"),
    )

    assert expand_profile_secrets(
        {"password": "${PG_PASSWORD}"},
        env={"PG_PASSWORD": "from-explicit-env"},
    ) == {"password": "from-explicit-env"}


def test_explicit_env_secret_with_escaped_dollar_is_literal():
    assert expand_profile_secrets(
        {"password": "${PG_PASSWORD}"},
        env={"PG_PASSWORD": "pa$$word"},
    ) == {"password": "pa$$word"}


def test_explicit_env_secret_with_single_dollar_is_literal():
    assert expand_profile_secrets(
        {"password": "${PG_PASSWORD}"},
        env={"PG_PASSWORD": "pa$word"},
    ) == {"password": "pa$word"}


def test_resolve_env_var_missing_returns_none():
    assert resolve_env_var("TOKEN", {}) is None


def test_resolve_env_var_explicit_env_value_is_literal():
    assert (
        resolve_env_var(
            "TOKEN",
            {"RAW_TOKEN": "from-raw", "TOKEN": "${RAW_TOKEN}"},
        )
        == "${RAW_TOKEN}"
    )


def test_expands_inside_larger_string(monkeypatch):
    monkeypatch.setenv("USER_NAME", "paul")
    monkeypatch.setenv("HOST_NAME", "db.local")
    assert expand_profile_secrets(
        {"url": "postgres://${USER_NAME}@${HOST_NAME}/x"}
    ) == {"url": "postgres://paul@db.local/x"}


def test_undefined_var_raises(monkeypatch):
    monkeypatch.delenv("NOT_SET", raising=False)
    with pytest.raises(MissingSecretError) as excinfo:
        expand_profile_secrets({"password": "${NOT_SET}"})
    assert "NOT_SET" in str(excinfo.value)


# ── Case / escape / pattern rules ──────────────────────────────────────────


def test_lowercase_ref_not_treated_as_var(monkeypatch):
    """``${foo}`` (lowercase) is not a valid identifier, so it is malformed."""
    monkeypatch.setenv("foo", "x")
    with pytest.raises(MissingSecretError):
        expand_profile_secrets({"password": "${foo}"})


def test_double_dollar_escapes_to_literal():
    # ``$$`` in a value becomes ``$`` — users with a literal $ in passwords
    # can escape once to avoid the substitution pass.
    assert expand_profile_secrets({"password": "a$$b"}) == {"password": "a$b"}


def test_escaped_uppercase_ref_stays_literal(monkeypatch):
    monkeypatch.setenv("FOO", "must-not-expand")

    assert expand_profile_secrets({"password": "$${FOO}"}) == {"password": "${FOO}"}


def test_escaped_uppercase_ref_can_mix_with_real_var(monkeypatch):
    monkeypatch.setenv("FOO", "must-not-expand")
    monkeypatch.setenv("BAR", "expanded")

    assert expand_profile_secrets({"password": "$${FOO}-${BAR}"}) == {
        "password": "${FOO}-expanded"
    }


def test_indirect_env_escaped_uppercase_ref_stays_literal(monkeypatch):
    monkeypatch.setenv("FOO", "must-not-expand")
    assert expand_profile_secrets(
        {"password": "${TOKEN}"},
        env={"TOKEN": "$${FOO}"},
    ) == {"password": "$${FOO}"}


def test_indirect_env_escaped_uppercase_ref_can_mix_with_real_var(monkeypatch):
    monkeypatch.setenv("FOO", "must-not-expand")
    assert expand_profile_secrets(
        {"password": "${TOKEN}"},
        env={"TOKEN": "$${FOO}-${BAR}", "BAR": "expanded"},
    ) == {"password": "$${FOO}-${BAR}"}


def test_escape_marker_text_in_secret_is_not_modified():
    assert expand_profile_secrets(
        {"password": "${TOKEN}"},
        env={"TOKEN": "abc__WREN_ESCAPED_DOLLAR__def"},
    ) == {"password": "abc__WREN_ESCAPED_DOLLAR__def"}


def test_indirect_secret_text_cannot_collide_with_escape_marker():
    assert expand_profile_secrets(
        {"password": "${TOKEN}"},
        env={
            "A": "\0WREN_ESCAPED_DOLLAR_",
            "B": "0\0",
            "TOKEN": "${A}${B}",
        },
    ) == {"password": "${A}${B}"}


def test_mixed_escape_and_var(monkeypatch):
    monkeypatch.setenv("X", "v")
    assert expand_profile_secrets({"k": "$${literal}-${X}"}) == {"k": "${literal}-v"}


# ── Nested structures ──────────────────────────────────────────────────────


def test_expands_inside_nested_dict(monkeypatch):
    monkeypatch.setenv("PG_PW", "hunter2")
    profile = {
        "datasource": "mysql",
        "host": "db.local",
        "kwargs": {"password": "${PG_PW}", "ssl_disabled": "true"},
    }
    expanded = expand_profile_secrets(profile)
    assert expanded["kwargs"]["password"] == "hunter2"
    assert expanded["kwargs"]["ssl_disabled"] == "true"
    assert expanded["host"] == "db.local"


def test_non_string_values_preserved(monkeypatch):
    profile = {"port": 5432, "ssl": True, "tags": ["a", "b"]}
    assert expand_profile_secrets(profile) == profile


def test_list_of_strings_expanded(monkeypatch):
    monkeypatch.setenv("A", "x")
    monkeypatch.setenv("B", "y")
    assert expand_profile_secrets({"names": ["${A}", "${B}"]}) == {"names": ["x", "y"]}


# ── .env file loading ──────────────────────────────────────────────────────


def test_dotenv_fallback_when_shell_lacks_var(tmp_path, monkeypatch):
    monkeypatch.delenv("FROM_DOTENV", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("FROM_DOTENV=from_file\n")
    assert expand_profile_secrets({"k": "${FROM_DOTENV}"}) == {"k": "from_file"}


def test_dotenv_load_does_not_resolve_unused_bad_values(tmp_path, monkeypatch):
    monkeypatch.delenv("UNUSED", raising=False)
    monkeypatch.delenv("USED", raising=False)
    monkeypatch.delenv("MISSING_SECRET", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("UNUSED=${MISSING_SECRET}\nUSED=ok\n")

    load_dotenv_paths_into_environ([env_file])

    assert os.environ["UNUSED"] == "${MISSING_SECRET}"
    assert os.environ["USED"] == "ok"


def test_default_dotenv_unused_bad_value_does_not_block_used_secret(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("UNUSED", raising=False)
    monkeypatch.delenv("USED", raising=False)
    monkeypatch.delenv("MISSING_SECRET", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("UNUSED=${MISSING_SECRET}\nUSED=ok\n")

    assert expand_profile_secrets({"k": "${USED}"}) == {"k": "ok"}


def test_explicit_dotenv_paths_resolve_without_global_loader(tmp_path, monkeypatch):
    env_file = tmp_path / "tenant.env"
    env_file.write_text("FROM_EXPLICIT_DOTENV=from_explicit_file\n")
    monkeypatch.setattr(
        profile_mod,
        "_ensure_env_loaded",
        lambda: pytest.fail("explicit dotenv_paths should not load global dotenv"),
    )

    assert expand_profile_secrets(
        {"k": "${FROM_EXPLICIT_DOTENV}"},
        dotenv_paths=[env_file],
    ) == {"k": "from_explicit_file"}


def test_explicit_dotenv_secret_with_escaped_dollar_is_literal(tmp_path):
    env_file = tmp_path / "tenant.env"
    env_file.write_text("PG_PASSWORD=pa$$word\n")

    assert expand_profile_secrets(
        {"password": "${PG_PASSWORD}"},
        dotenv_paths=[env_file],
    ) == {"password": "pa$$word"}


def test_explicit_dotenv_secret_with_single_dollar_is_literal(tmp_path):
    env_file = tmp_path / "tenant.env"
    env_file.write_text("PG_PASSWORD=pa$word\n")

    assert expand_profile_secrets(
        {"password": "${PG_PASSWORD}"},
        dotenv_paths=[env_file],
    ) == {"password": "pa$word"}


def test_explicit_dotenv_interpolation_uses_controlled_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANT_SECRET", "from-process")
    env_file = tmp_path / "tenant.env"
    env_file.write_text(
        "TENANT_SECRET=from-dotenv\n"
        "TOKEN=${TENANT_SECRET}\n"
        "DSN=postgres://${TOKEN}@db.local/app\n"
    )

    assert expand_profile_secrets(
        {
            "password": "${TENANT_SECRET}",
            "token": "${TOKEN}",
            "dsn": "${DSN}",
        },
        env={"TENANT_SECRET": "from-explicit-env"},
        dotenv_paths=[env_file],
    ) == {
        "password": "from-explicit-env",
        "token": "from-explicit-env",
        "dsn": "postgres://from-explicit-env@db.local/app",
    }


def test_resolve_env_var_resolves_dotenv_indirection(tmp_path):
    env_file = tmp_path / "tenant.env"
    env_file.write_text("RAW_TOKEN=from-raw-token\nTOKEN=${RAW_TOKEN}\n")
    store = profile_mod.ProfileStore(
        profiles_file=tmp_path / "profiles.yml",
        dotenv_paths=[env_file],
    )

    assert resolve_env_var("TOKEN", store.expansion_env()) == "from-raw-token"


def test_dotenv_escaped_uppercase_ref_stays_literal(tmp_path, monkeypatch):
    monkeypatch.setenv("FOO", "must-not-expand")
    env_file = tmp_path / "tenant.env"
    env_file.write_text("TOKEN=$${FOO}\n")

    assert expand_profile_secrets(
        {"password": "${TOKEN}"},
        dotenv_paths=[env_file],
    ) == {"password": "$${FOO}"}


def test_dotenv_escaped_uppercase_ref_can_mix_with_real_var(tmp_path, monkeypatch):
    monkeypatch.setenv("FOO", "must-not-expand")
    env_file = tmp_path / "tenant.env"
    env_file.write_text("TOKEN=$${FOO}-${BAR}\nBAR=expanded\n")

    assert expand_profile_secrets(
        {"password": "${TOKEN}"},
        dotenv_paths=[env_file],
    ) == {"password": "$${FOO}-expanded"}


def test_dotenv_indirect_missing_secret_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING_SECRET", raising=False)
    env_file = tmp_path / "tenant.env"
    env_file.write_text("TOKEN=${MISSING_SECRET}\n")

    with pytest.raises(MissingSecretError, match="MISSING_SECRET"):
        expand_profile_secrets(
            {"token": "${TOKEN}"},
            dotenv_paths=[env_file],
        )


def test_dotenv_indirect_secret_cycle_raises(tmp_path):
    env_file = tmp_path / "tenant.env"
    env_file.write_text("A=${B}\nB=${A}\n")

    with pytest.raises(MissingSecretError, match="Circular"):
        expand_profile_secrets(
            {"token": "${A}"},
            dotenv_paths=[env_file],
        )


def test_shell_export_beats_dotenv(tmp_path, monkeypatch):
    """Process environment must win so ops can override per-invocation."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("CONTEST=from_file\n")
    monkeypatch.setenv("CONTEST", "from_shell")
    assert expand_profile_secrets({"k": "${CONTEST}"}) == {"k": "from_shell"}


def test_user_global_env_is_used(tmp_path, monkeypatch):
    """``~/.wren/.env`` provides a fallback for operators sharing secrets
    across multiple projects."""
    monkeypatch.delenv("GLOBAL_VAR", raising=False)
    wren_home = tmp_path / ".wren"
    wren_home.mkdir()
    (wren_home / ".env").write_text("GLOBAL_VAR=global\n")
    monkeypatch.setattr(profile_mod, "_WREN_HOME", wren_home)
    monkeypatch.chdir(tmp_path)  # no project-local .env
    assert expand_profile_secrets({"k": "${GLOBAL_VAR}"}) == {"k": "global"}


def test_project_root_env_loaded_when_cwd_is_subdir(tmp_path, monkeypatch):
    """A .env at the project root is picked up even when cwd is a subfolder
    (mirrors the typical ``cd subdir && wren --sql`` usage)."""
    monkeypatch.delenv("PROJECT_VAR", raising=False)
    (tmp_path / "wren_project.yml").write_text("name: test\n")
    (tmp_path / ".env").write_text("PROJECT_VAR=from_root\n")
    subdir = tmp_path / "sub"
    subdir.mkdir()
    monkeypatch.chdir(subdir)
    assert expand_profile_secrets({"k": "${PROJECT_VAR}"}) == {"k": "from_root"}


def test_legacy_dotenv_indirect_missing_secret_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("TOKEN", raising=False)
    monkeypatch.delenv("MISSING_SECRET", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("TOKEN=${MISSING_SECRET}\n")

    with pytest.raises(MissingSecretError, match="MISSING_SECRET"):
        expand_profile_secrets({"token": "${TOKEN}"})


def test_legacy_dotenv_indirect_secret_cycle_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("A", raising=False)
    monkeypatch.delenv("B", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("A=${B}\nB=${A}\n")

    with pytest.raises(MissingSecretError, match="Circular"):
        expand_profile_secrets({"token": "${A}"})


def test_custom_profile_store_ignores_cwd_dotenv_and_process_env(tmp_path, monkeypatch):
    cwd = tmp_path / "outside-cwd"
    cwd.mkdir()
    project_path = tmp_path / "project"
    project_path.mkdir()
    wren_home = tmp_path / "tenant-home"
    wren_home.mkdir()

    (cwd / ".env").write_text("TENANT_HOST=from-cwd\nCWD_ONLY=from-cwd\n")
    (project_path / "wren_project.yml").write_text("schema_version: 1\n")
    (project_path / ".env").write_text("TENANT_HOST=from-project\n")
    (wren_home / ".env").write_text("HOME_TOKEN=from-home\n")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("TENANT_HOST", "from-process")
    monkeypatch.setenv("CWD_ONLY", "from-process")

    store = profile_mod.ProfileStore(
        wren_home=wren_home,
        profiles_file=wren_home / "profiles.yml",
    )
    env = store.expansion_env(project_path=project_path)

    assert env["TENANT_HOST"] == "from-project"
    assert env["HOME_TOKEN"] == "from-home"
    assert "CWD_ONLY" not in env
    assert store.expand_profile_secrets(
        {"host": "${TENANT_HOST}", "token": "${HOME_TOKEN}"},
        project_path=project_path,
    ) == {"host": "from-project", "token": "from-home"}


def test_profile_store_rejects_env_without_profile_source():
    with pytest.raises(ValueError, match="env/dotenv_paths only define secret sources"):
        profile_mod.ProfileStore(env={"TENANT_HOST": "tenant-a.db"})


def test_profile_store_rejects_dotenv_paths_without_profile_source(tmp_path):
    env_file = tmp_path / "tenant.env"
    env_file.write_text("TENANT_HOST=tenant-a.db\n")

    with pytest.raises(ValueError, match="env/dotenv_paths only define secret sources"):
        profile_mod.ProfileStore(dotenv_paths=[env_file])


def test_module_level_defaults_keep_legacy_dotenv_and_profiles(tmp_path, monkeypatch):
    profiles_file = tmp_path / "profiles.yml"
    monkeypatch.setattr(profile_mod, "_WREN_HOME", tmp_path)
    monkeypatch.setattr(profile_mod, "_PROFILES_FILE", profiles_file)
    monkeypatch.delenv("LEGACY_SECRET", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LEGACY_SECRET=from-cwd\n")

    profile_mod.add_profile(
        "legacy",
        {"datasource": "duckdb", "path": "${LEGACY_SECRET}"},
        activate=True,
    )

    assert profile_mod.list_profiles()["legacy"]["path"] == "${LEGACY_SECRET}"
    assert expand_profile_secrets({"path": "${LEGACY_SECRET}"}) == {"path": "from-cwd"}


# ── Debug must not expand ──────────────────────────────────────────────────


def test_debug_profile_returns_literal_placeholder(tmp_path, monkeypatch):
    """``wren profile debug`` shows the ``${VAR}`` text, never the real value."""
    profiles_file = tmp_path / "profiles.yml"
    monkeypatch.setattr(profile_mod, "_WREN_HOME", tmp_path)
    monkeypatch.setattr(profile_mod, "_PROFILES_FILE", profiles_file)

    profile_mod.add_profile(
        "pg",
        {
            "datasource": "postgres",
            "host": "db.local",
            "password": "${PG_PW}",
        },
    )
    monkeypatch.setenv("PG_PW", "would_leak_if_expanded")

    info = profile_mod.debug_profile("pg")
    assert info["config"]["password"] == "***"  # masked by debug, not expanded
    # The raw stored value should also still be the placeholder
    raw = profile_mod._load_raw()["profiles"]["pg"]
    assert raw["password"] == "${PG_PW}"


def test_profile_store_expands_with_explicit_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANT_PASSWORD", "from-process")
    store = profile_mod.ProfileStore(
        profiles_file=tmp_path / "profiles.yml",
        env={"TENANT_PASSWORD": "from-store-env"},
    )

    assert store.expand_profile_secrets({"password": "${TENANT_PASSWORD}"}) == {
        "password": "from-store-env"
    }
