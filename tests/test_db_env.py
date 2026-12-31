import db


def test_environment_variables_override_the_env_file(monkeypatch):
    monkeypatch.setenv("POSTGRES_PORT", "5999")
    assert db.load_env()["POSTGRES_PORT"] == "5999"


def test_a_missing_env_file_is_fine(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "ROOT", tmp_path)
    monkeypatch.setenv("POSTGRES_DB", "example")
    assert db.load_env()["POSTGRES_DB"] == "example"