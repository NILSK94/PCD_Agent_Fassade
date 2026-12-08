import pytest


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    """Tests never depend on a developer's environment (model settings live in Codex)."""
    for name in ("OPENAI_API_KEY", "SAIA_API_KEY", "SCANBIM_RESEARCH_DIR"):
        monkeypatch.delenv(name, raising=False)
