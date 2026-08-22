import os

from stock_agent.config import load_project_env


def test_project_env_loads_missing_values_without_overriding_shell(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("EXISTING=from-file\nMISSING=loaded\n", encoding="utf-8")
    monkeypatch.setenv("EXISTING", "from-shell")
    monkeypatch.delenv("MISSING", raising=False)
    monkeypatch.setattr("stock_agent.config.PROJECT_ROOT", tmp_path)

    assert load_project_env() is True
    assert os.environ["EXISTING"] == "from-shell"
    assert os.environ["MISSING"] == "loaded"
