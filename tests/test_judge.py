import json
import pathlib

import pytest

from compliance_agent import judge_audit as judge_check
from compliance_agent.cli import resolve_judge

ANSWER = {
    "plan": [{"step": "Register the algo with the exchange", "why": "rule", "citations": []}],
    "not_allowed": [],
    "open_questions": [],
    "usage": {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0, "models": []},
}


def test_judge_must_be_named(monkeypatch):
    monkeypatch.delenv("JUDGE_MODEL_ID", raising=False)
    with pytest.raises(SystemExit, match="JUDGE_MODEL_ID"):
        resolve_judge(None, ["a", "b"], pathlib.Path("models.yaml"))
    with pytest.raises(SystemExit, match="not in"):
        resolve_judge("zzz", ["a", "b"], pathlib.Path("models.yaml"))
    monkeypatch.setenv("JUDGE_MODEL_ID", "b")
    assert resolve_judge(None, ["a", "b"], pathlib.Path("models.yaml")) == "b"
    assert resolve_judge("a", ["a", "b"], pathlib.Path("models.yaml")) == "a"  # flag wins


def test_judge_check_samples_blind_and_scores_agreement(tmp_path):
    report = tmp_path / "run"
    report.mkdir()
    rows = [{"id": "s01", "error": None, "answer": ANSWER,
             "key_points_missed": ["Clients must give the broker a static IP that is mapped to their API key"]}]
    (report / "end_to_end_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    items = judge_check.sample_verdicts(report, pathlib.Path("eval/scenarios.jsonl"), n=4)
    assert len(items) == 4 and sum(not i["judge_covered"] for i in items) == 1  # the only missed point is taken

    out = tmp_path / "check"
    judge_check.write_worksheet(items, out, report)
    labels = (out / "labels.csv").read_text()
    assert "judge" not in labels.splitlines()[0]  # the person labelling never sees the verdict
    with pytest.raises(ValueError, match="unlabelled"):
        judge_check.agreement(out)

    key = json.loads((out / "key.json").read_text())["judge_covered"]
    lines = labels.splitlines()
    filled = [lines[0]]
    for line in lines[1:]:  # agree on every item except item 1
        item = line.split(",", 1)[0]
        verdict = key[item] if item != "1" else not key[item]
        filled.append(line[: line.rindex(",,")] + ("," + ("yes" if verdict else "no") + ","))
    (out / "labels.csv").write_text("\n".join(filled) + "\n")
    result = judge_check.agreement(out)
    assert result["items"] == 4 and result["agreement_pct"] == 75.0 and result["disagreements"] == ["1"]


def test_forbidden_statements_are_judged_separately_from_key_points():
    import asyncio

    from compliance_agent import benchmark as ev
    from compliance_agent.providers import LLMResponse, ModelSpec as ModelConfig
    from compliance_agent.agent import AgentResult as PlanResult
    from compliance_agent.manifest import load_manifest
    from compliance_agent.contracts import PlanResponse

    seen = []

    class FakeLLM:
        async def complete(self, cfg, system, user, max_tokens=2048):
            seen.append((system, user))
            if "must not make" in system:
                txt = '{"results": [{"id": 1, "asserted": false}]}'
            else:
                txt = json.dumps(
                    {
                        "coverage": [{"id": 1, "covered": True}],
                        "support": [{"id": 1, "supported": True}],
                    }
                )
            return LLMResponse(txt, 10, 10, cfg.id, 0.0, 1)

    class FakePlanner:
        async def run(self, scenario, max_cost_usd):
            return PlanResult(PlanResponse.model_validate(ANSWER), [], [])

    scenario = ev.EvalScenario("x1", "a scenario", ("plan",), ({"point": "Register the algo"},), (), (), ("No registration is needed",), False, False)
    judge = ModelConfig("judge", "openai", "http://x/v1", "", "judge", 1.0, 1.0, 600, 1_000_000)
    manifest = load_manifest(pathlib.Path(__file__).resolve().parents[1] / "documents" / "manifest.yaml")
    report = asyncio.run(ev.evaluate_end_to_end(FakePlanner(), FakeLLM(), judge, manifest, [scenario], 1.0))

    row = report["rows"][0]
    assert row["accuracy"] == 1.0 and row["forbidden_stated"] == []
    coverage = [u for s, u in seen if "must not make" not in s]
    forbidden = [u for s, u in seen if "must not make" in s]
    assert "No registration is needed" not in coverage[0] and "No registration is needed" in forbidden[0]


def test_judge_retries_transient_llm_error(monkeypatch):
    import asyncio

    from compliance_agent import benchmark as ev
    from compliance_agent.providers import LLMProviderError, LLMResponse, ModelSpec as ModelConfig

    async def no_sleep(_):
        return None

    monkeypatch.setattr(ev.asyncio, "sleep", no_sleep)

    class FlakyLLM:
        def __init__(self):
            self.calls = 0

        async def complete(self, cfg, system, user, max_tokens=2048):
            self.calls += 1
            if self.calls == 1:
                raise LLMProviderError("nemotron-super: provider error 502")
            return LLMResponse('{"results": [{"id": 1, "covered": true}]}', 10, 10, cfg.id, 0.0, 1)

    judge = ModelConfig("judge", "openai", "http://x/v1", "", "judge", 1.0, 1.0, 600, 1_000_000)
    flaky = FlakyLLM()
    verdicts, _ = asyncio.run(ev._judge(flaky, judge, "sys", "usr", 1, "covered"))
    assert verdicts == [True] and flaky.calls == 2


def test_resolve_usable_judge_auto_selects_and_preflight_blocks_broken_judge(monkeypatch) -> None:
    import asyncio
    import httpx
    from compliance_agent import benchmark as ev
    from compliance_agent.cli import resolve_usable_judge
    from compliance_agent.providers import LLMClient, ModelSpec as ModelConfig

    monkeypatch.delenv("NV_KEY", raising=False)
    monkeypatch.setenv("OAI_KEY", "sk-ok")
    nv = ModelConfig("nemotron-super", "openai", "http://nv/v1", "NV_KEY", "nv", 0.15, 0.5, 15, 400_000)
    cheap_oai = ModelConfig("oai-mini", "openai", "http://oai/v1", "OAI_KEY", "m1", 0.1, 0.4, 60, 100_000)
    strong_oai = ModelConfig("oai-strong", "openai", "http://oai/v1", "OAI_KEY", "m2", 1.0, 4.0, 60, 100_000)

    monkeypatch.setenv("JUDGE_MODEL_ID", "nemotron-super")
    assert resolve_usable_judge(None, [nv, cheap_oai, strong_oai], pathlib.Path("models.yaml")) == "oai-strong"

    monkeypatch.setenv("JUDGE_MODEL_ID", "removed-model")
    assert resolve_usable_judge(None, [cheap_oai, strong_oai], pathlib.Path("models.yaml")) == "oai-strong"

    with pytest.raises(SystemExit, match="no usable"):
        monkeypatch.delenv("OAI_KEY", raising=False)
        resolve_usable_judge(None, [nv, strong_oai], pathlib.Path("models.yaml"))

    client = LLMClient(transport=httpx.MockTransport(lambda _r: httpx.Response(401, json={"error": "bad key"})))
    with pytest.raises(SystemExit, match="failed preflight"):
        asyncio.run(ev.preflight_judge(client, strong_oai))
