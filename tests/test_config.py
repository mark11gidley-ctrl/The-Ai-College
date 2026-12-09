import pytest

from aistudio.config import ConfigError, RunConfig, default_config


def test_defaults_validate_and_roundtrip(tmp_path):
    c = default_config(name="x")
    c.validate()
    p = tmp_path / "c.yaml"
    c.dump(p)
    again = RunConfig.load(p)
    assert again.config_hash() == c.config_hash()


def test_hash_changes_with_any_field():
    a = default_config(name="x")
    b = default_config(name="x", train={"lr": 0.07})
    assert a.config_hash() != b.config_hash()


def test_int_accepted_where_float_expected():
    c = default_config(name="x", train={"lr": 1})
    assert isinstance(c.train.lr, float) and c.train.lr == 1.0


def test_bool_is_not_accepted_as_number():
    with pytest.raises(ConfigError, match="config.train.epochs"):
        default_config(name="x", train={"epochs": True})


def test_wrong_type_is_named():
    with pytest.raises(ConfigError, match="config.train.batch_size: expected int, got str"):
        default_config(name="x", train={"batch_size": "16"})


def test_unknown_field_lists_valid_ones():
    with pytest.raises(ConfigError, match="unknown field"):
        default_config(name="x", train={"learning_rate": 0.1})


def test_rejects_secret_like_keys_in_file(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("name: x\napi_key: abc123\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        RunConfig.load(p)


def test_env_reference_expands_and_missing_env_fails(tmp_path, monkeypatch):
    p = tmp_path / "e.yaml"
    p.write_text("name: x\ntags: ['${env:AISTUDIO_TAG}']\n", encoding="utf-8")
    monkeypatch.setenv("AISTUDIO_TAG", "nightly")
    assert RunConfig.load(p).tags == ["nightly"]
    monkeypatch.delenv("AISTUDIO_TAG")
    with pytest.raises(ConfigError):
        RunConfig.load(p)


@pytest.mark.parametrize("train, field", [
    ({"lr": 0}, "config.train.lr"),
    ({"epochs": 0}, "config.train.epochs"),
    ({"scheduler": "exponential"}, "config.train.scheduler"),
    ({"precision": "bf16"}, "config.train.precision"),
])
def test_validation_rejects_bad_values(train, field):
    with pytest.raises(ConfigError, match=field.replace(".", r"\.")):
        default_config(name="x", train=train)
