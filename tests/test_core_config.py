from rag_service.core.config import Settings
from rag_service.main import create_app


def test_settings_parse_lists(monkeypatch):
    monkeypatch.setenv("API_KEYS", "key-a, key-b ,")
    monkeypatch.setenv("CORS_ORIGINS", "http://a.test,http://b.test")
    settings = Settings()
    assert settings.api_key_list == ["key-a", "key-b"]
    assert settings.cors_origin_list == ["http://a.test", "http://b.test"]


def test_create_app_uses_settings():
    app = create_app(Settings(app_name="Custom-RAG", app_version="9.9.9"))
    assert app.title == "Custom-RAG"
    assert app.version == "9.9.9"
    assert app.state.settings.app_name == "Custom-RAG"


def test_logging_can_be_configured():
    from rag_service.core.logging import configure_logging, get_logger

    configure_logging("DEBUG", json_logs=False)
    log = get_logger("test")
    log.info("hello", value=1)
