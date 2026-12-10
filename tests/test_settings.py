import pytest

from aistudio import settings as S


def _user(tmp_path, text):
    p = tmp_path / "user.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_apply_with_no_files(tmp_path):
    values, sources = S.resolve(tmp_path, environ={}, user_file=tmp_path / "none.toml")
    assert values["training.default_profile"] == "balanced"
    assert set(sources.values()) == {"default"}


def test_precedence_cli_over_env_over_project_over_user(tmp_path, monkeypatch):
    user = _user(tmp_path, '[storage]\ncheckpoint_top_k = 4\n')
    (tmp_path / S.PROJECT_FILE).write_text("[storage]\ncheckpoint_top_k = 6\n", encoding="utf-8")
    env = {"AISTUDIO_STORAGE_CHECKPOINT_TOP_K": "8"}
    v, src = S.resolve(tmp_path, environ=env, user_file=user)
    assert v["storage.checkpoint_top_k"] == 8 and src["storage.checkpoint_top_k"] == "environment"
    v, src = S.resolve(tmp_path, environ={}, user_file=user)
    assert v["storage.checkpoint_top_k"] == 6 and "project file" in src["storage.checkpoint_top_k"]
    (tmp_path / S.PROJECT_FILE).unlink()
    v, src = S.resolve(tmp_path, environ={}, user_file=user)
    assert v["storage.checkpoint_top_k"] == 4 and "user file" in src["storage.checkpoint_top_k"]
    v, src = S.resolve(tmp_path, cli={"storage.checkpoint_top_k": 1}, environ=env, user_file=user)
    assert v["storage.checkpoint_top_k"] == 1 and src["storage.checkpoint_top_k"] == "command line"


def test_secret_looking_key_in_a_file_is_refused(tmp_path):
    user = _user(tmp_path, '[serving]\napi_key = "abc"\n')
    with pytest.raises(S.SettingsError, match="looks like a secret"):
        S.resolve(tmp_path, environ={}, user_file=user)


def test_secret_cannot_be_set_into_a_file(tmp_path):
    with pytest.raises(S.SettingsError, match="unknown setting|cannot be stored"):
        S.set_value("serving.api_key", "x", project_root=tmp_path)


def test_unknown_key_in_a_file_is_an_error_that_names_it(tmp_path):
    user = _user(tmp_path, "[training]\nmystery = 3\n")
    with pytest.raises(S.SettingsError, match="unknown setting 'training.mystery'"):
        S.resolve(tmp_path, environ={}, user_file=user)


def test_bad_value_names_source_and_fix(tmp_path):
    user = _user(tmp_path, '[training]\ndefault_profile = "nope"\n')
    with pytest.raises(S.SettingsError) as exc:
        S.resolve(tmp_path, environ={}, user_file=user)
    assert "training.default_profile" in str(exc.value) and "one of" in str(exc.value)


def test_non_loopback_host_refused_everywhere(tmp_path):
    with pytest.raises(S.SettingsError, match="not a loopback"):
        S.resolve(tmp_path, cli={"serving.host": "10.0.0.5"}, environ={}, user_file=tmp_path / "x.toml")
    v, _ = S.resolve(tmp_path, cli={"serving.host": "localhost"}, environ={}, user_file=tmp_path / "x.toml")
    assert v["serving.host"] == "localhost"


def test_telemetry_is_fixed_off(tmp_path):
    with pytest.raises(S.SettingsError):
        S.resolve(tmp_path, cli={"privacy.telemetry": "on"}, environ={}, user_file=tmp_path / "x.toml")


def test_set_and_reset_roundtrip_writes_the_project_file(tmp_path):
    path = S.set_value("training.default_patience", 5, project_root=tmp_path)
    v, _ = S.resolve(tmp_path, environ={}, user_file=tmp_path / "x.toml")
    assert v["training.default_patience"] == 5 and path.name == S.PROJECT_FILE
    S.reset_value("training.default_patience", project_root=tmp_path)
    v, _ = S.resolve(tmp_path, environ={}, user_file=tmp_path / "x.toml")
    assert v["training.default_patience"] == 3


def test_toml_syntax_error_names_the_file(tmp_path):
    user = _user(tmp_path, "[storage\ndata_dir = 'x'\n")
    with pytest.raises(S.SettingsError, match="user.toml"):
        S.resolve(tmp_path, environ={}, user_file=user)


def test_settings_profile_activation_and_precedence(tmp_path):
    (tmp_path / S.PROJECT_FILE).write_text(
        "[storage]\ncache_max_gb = 20.0\n\n[profile.laptop.storage]\ncache_max_gb = 1.5\n", encoding="utf-8")
    S.set_active_profile("laptop", project_root=tmp_path)
    v, src = S.resolve(tmp_path, environ={}, user_file=tmp_path / "x.toml")
    assert v["storage.cache_max_gb"] == 1.5 and "settings profile laptop" in src["storage.cache_max_gb"]
    v, _ = S.resolve(tmp_path, environ={}, user_file=tmp_path / "x.toml", profile=None)
    assert v["storage.cache_max_gb"] == 1.5


def test_missing_settings_profile_is_a_clear_error(tmp_path):
    (tmp_path / S.PROJECT_FILE).write_text("[active]\nprofile = \"ghost\"\n", encoding="utf-8")
    with pytest.raises(S.SettingsError, match="not defined"):
        S.resolve(tmp_path, environ={}, user_file=tmp_path / "x.toml")


def test_validate_all_collects_every_problem(tmp_path):
    user = _user(tmp_path, '[training]\ndefault_profile = "nope"\n[storage]\nretention_days = -1\n')
    problems = S.validate_all(tmp_path, environ={}, user_file=user)
    assert len(problems) == 2
    assert any("training.default_profile" in p for p in problems)
    assert any("storage.retention_days" in p for p in problems)
