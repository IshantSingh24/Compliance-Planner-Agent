"""Tests for GET /v1/models endpoint."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from compliance_agent.providers import ModelSpec
from compliance_agent.server import app


def test_list_models_exposes_chains_and_redacts_secrets(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "super-secret-value")
    monkeypatch.delenv("TEST_KEY_B", raising=False)

    specs = {
        "m-fast": ModelSpec(
            id="m-fast",
            api="openai",
            base_url="https://api.example.com/v1",
            api_key_env="TEST_KEY_A",
            model="fast-1",
            price_input_per_m=0.1,
            price_output_per_m=0.4,
            requests_per_minute=60,
            tokens_per_minute=100_000,
        ),
        "m-backup": ModelSpec(
            id="m-backup",
            api="anthropic",
            base_url="https://api.anthropic.com/v1",
            api_key_env="TEST_KEY_B",
            model="claude-test",
            price_input_per_m=1.0,
            price_output_per_m=5.0,
            requests_per_minute=30,
            tokens_per_minute=50_000,
        ),
    }
    router = SimpleNamespace(models=specs, usable=lambda spec: spec.id == "m-fast")
    app.state.agent = SimpleNamespace(
        _router=router,
        chains={"decompose": ["m-fast"], "plan": ["m-fast", "m-backup"], "verify": ["m-fast"]},
    )

    client = TestClient(app, raise_server_exceptions=False)
    r = client.get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["steps"] == {
        "understand": ["m-fast"],
        "draft": ["m-fast", "m-backup"],
        "verify": ["m-fast"],
    }
    assert len(body["models"]) == 2
    by_id = {m["id"]: m for m in body["models"]}
    assert by_id["m-fast"]["usable"] is True
    assert by_id["m-backup"]["usable"] is False
    assert by_id["m-fast"]["price_per_million_tokens"] == {"input": 0.1, "output": 0.4}
    assert "super-secret-value" not in r.text
    assert "TEST_KEY_A" not in r.text
