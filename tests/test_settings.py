from app.settings import ServiceSettings, load_service_settings


def test_checkpoint_ttl_defaults_to_a_day_and_is_configurable(monkeypatch):
    monkeypatch.delenv("CHECKPOINT_TTL_MINUTES", raising=False)
    assert load_service_settings().checkpoint_ttl_minutes == ServiceSettings.checkpoint_ttl_minutes == 1440

    monkeypatch.setenv("CHECKPOINT_TTL_MINUTES", "30")
    assert load_service_settings().checkpoint_ttl_minutes == 30
