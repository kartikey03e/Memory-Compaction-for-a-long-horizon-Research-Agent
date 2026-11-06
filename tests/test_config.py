import pytest
from pydantic import ValidationError

from memcomp.config import Settings, get_settings


def test_env_overrides_and_budgets_are_separate(monkeypatch):
    monkeypatch.setenv("STORAGE_BUDGET_B", "1000")
    monkeypatch.setenv("RETRIEVAL_BUDGET_R", "300")
    get_settings.cache_clear()
    s = get_settings()
    assert (s.storage_budget_b, s.retrieval_budget_r) == (1000, 300)
    assert s.db_backend == "sqlite"


def test_dotenv_file_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("STORAGE_BUDGET_B", raising=False)
    (tmp_path / ".env").write_text("STORAGE_BUDGET_B=777\nMYSQL_PASSWORD=s3cret\n")
    s = Settings()
    assert s.storage_budget_b == 777
    assert "s3cret" not in repr(s)  # SecretStr never printed
    assert s.mysql_password.get_secret_value() == "s3cret"


def test_invalid_values_rejected(monkeypatch):
    with pytest.raises(ValidationError):
        Settings(storage_budget_b=0)
    with pytest.raises(ValidationError):  # R + output must fit in the context window
        Settings(retrieval_budget_r=8000, llm_num_ctx=8192, llm_max_output_tokens=1024)


def test_config_hash_deterministic_and_ignores_infrastructure():
    a = Settings(mysql_host="a", mysql_password="x")
    b = Settings(mysql_host="b", mysql_password="y")
    assert a.config_hash() == b.config_hash()
    assert a.config_hash() != Settings(storage_budget_b=123).config_hash()
    assert a.config_hash({"strategy": "M-I"}) != a.config_hash({"strategy": "M-II"})
