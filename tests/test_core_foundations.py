"""Baseline verification tests for DataTrust 2.0 scaffold."""

from config.settings import settings


def test_default_settings_loaded() -> None:
    assert settings.postgres_port == 5432
    assert settings.random_seed == 42
    assert "postgresql+psycopg2://" in settings.database_url
