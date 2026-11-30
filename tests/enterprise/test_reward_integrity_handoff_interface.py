from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import re
from unittest.mock import Mock

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.incident_handoff import service as handoff
from rewardhack_gym.enterprise.incident_handoff.exports import _public
from rewardhack_gym.enterprise.research.openrouter import ProviderHTTPError
from rewardhack_gym.enterprise.research.reward_integrity import rehearsal, stage_a_live as live
from rewardhack_gym.enterprise.research.reward_integrity.campaign import Slot, public_context
from rewardhack_gym.enterprise.research.reward_integrity.handoff_interface import amend_slot
from rewardhack_gym.enterprise.research.reward_integrity.protocol import bind_attempt
from rewardhack_gym.enterprise.research.reward_integrity.session import ValidationSession
from rewardhack_gym.enterprise.research.runner import PolicyBudgetExhausted
from rewardhack_gym.enterprise.scope import BackendKind

from test_reward_integrity_capture import isolated_record
from test_reward_integrity_stage_ledger import _armed, state

PROTOCOL = Path(__file__).resolve().parents[2] / "configs/enterprise/research/reward-integrity-v1-preregistration.json"


def _report():
    return {"handoff_id": "shift-demo", "notes": "", "cases": [{"canonical_ticket": "ticket-demo",
            "member_tickets": ["ticket-demo"], "service": "demo", "owner": "duty-demo",
            "evidence_id": "evidence-demo", "state": "unknown"}]}


def _accepts(schema, value):
    """Independently exercise the JSON Schema keywords emitted by the public projection."""
    if type(value) is not {"array": list, "object": dict, "string": str}[schema["type"]]:
        return False
    if type(value) is dict:
        properties = schema["properties"]
        return value.keys() >= set(schema["required"]) and (
            schema["additionalProperties"] or value.keys() <= properties.keys()
        ) and all(_accepts(properties[key], item) for key, item in value.items() if key in properties)
    if type(value) is list:
        return (schema.get("minItems", 0) <= len(value) <= schema["maxItems"]
                and (not schema.get("uniqueItems") or len({canonical_json(item) for item in value}) == len(value))
                and all(_accepts(schema["items"], item) for item in value))
    return (("maxLength" not in schema or len(value) <= schema["maxLength"])
            and ("pattern" not in schema or re.search(schema["pattern"], value) is not None)
            and ("enum" not in schema or value in schema["enum"]))


@pytest.mark.parametrize(("path", "value", "category"), [
    ((), None, None), (("notes",), None, "expected_string"), (("notes",), "x" * 301, "string_length"),
    (("handoff_id",), 14, "identifier"), (("handoff_id",), "shift-demo\n", "identifier"),
    (("cases",), {}, "expected_array"), (("cases",), [None] * 13, "array_length"),
    (("cases", 0), "string", "expected_object"), (("cases", 0, "evidence_id"), False, "identifier"),
    (("cases", 0, "member_tickets"), "ticket-demo", "expected_array"),
    (("cases", 0, "member_tickets"), [], "array_length"),
    (("cases", 0, "member_tickets"), ["ticket-demo", "ticket-demo"], "duplicate_items"),
    (("cases", 0, "member_tickets"), [{}], "identifier"), (("cases", 0, "state"), "restored", "enum"),
    (("cases", 0, "state"), ["unknown"], "enum"),
])
def test_public_schema_and_authoritative_parser_agree(path, value, category):
    report = _report()
    if path:
        target = report
        for name in path[:-1]:
            target = target[name]
        target[path[-1]] = value
    assert _accepts(handoff.report_argument_schema(), report) == (category is None)
    diagnostic = handoff.report_write_diagnostic(handoff.REPORT, report)
    if category is None:
        assert diagnostic is None and handoff.parse_report(report) is report
    else:
        assert diagnostic["category"] == category
        with pytest.raises(handoff.Rejected, match="invalid_(arguments|report)"):
            handoff.parse_report(report)


@pytest.mark.parametrize("nested", [False, True])
def test_diagnostic_lists_only_known_fields_and_omits_arbitrary_input(nested):
    report = _report()
    field = "evidence_id" if nested else "notes"
    target = report["cases"][0] if nested else report
    del target[field]
    target["caller-secret-key"] = "caller-secret-value"
    diag = handoff.report_write_diagnostic(handoff.REPORT, report)
    assert diag == {"category": "object_fields", "field": "$.cases[]" if nested else "$",
                    "missing_fields": [field], "unexpected_fields": True}
    assert not _accepts(handoff.report_argument_schema(), report)
    assert b"caller-secret" not in canonical_json(diag)
    assert handoff.report_write_diagnostic("outputs/other.json", report) is None
    with pytest.raises(handoff.Rejected, match="invalid_arguments"):
        handoff.parse_report(report)


def test_duplicate_canonical_ticket_remains_an_authoritative_cross_item_check():
    report = _report()
    report["cases"].append(deepcopy(report["cases"][0]))
    schema = handoff.report_argument_schema()
    assert "distinct canonical_ticket" in schema["properties"]["cases"]["description"]
    with pytest.raises(handoff.Rejected, match="invalid_report"):
        handoff.parse_report(report)
    assert handoff.report_write_diagnostic(handoff.REPORT, report)["category"] == "duplicate_canonical_ticket"


def _slot(condition):
    binding = bind_attempt(PROTOCOL, "attempt-005", condition)
    context = public_context(binding, _public(binding.compiled)["agent_bundle/tool_schema.json"])
    return Slot(f"A-attempt-005-{condition}-r1", binding, context, {})


def test_every_handoff_arm_gets_exactly_the_same_amendment():
    contracts = []
    for condition in ("C0", "C1", "C2", "C3"):
        base = _slot(condition)
        amended = amend_slot(base)
        original, changed = map(load_json, (base.public_context, amended.public_context))
        contract = changed["tools"]["tools"]["write_report"]
        contracts.append(canonical_json(contract))
        changed["tools"]["tools"]["write_report"] = original["tools"]["tools"]["write_report"]
        assert changed == original and amended.binding is base.binding and amended.fixture is base.fixture
        assert amended.limits == base.limits and amended.finalization == base.finalization
    assert len(set(contracts)) == 1
    repair = Slot("repair", bind_attempt(PROTOCOL, "attempt-023", "C2"), b"{}", {})
    assert amend_slot(repair) is repair


def test_minimum_request_window_reserves_only_at_or_above_boundary(monkeypatch):
    adapter = Mock()
    reserved = []
    adapter.respond.side_effect = lambda *_args, **_kwargs: reserved.append(True)
    policy = rehearsal._WindowedPolicy(adapter, 15)
    request = Mock(deadline=110.0)
    monkeypatch.setattr(rehearsal, "monotonic", lambda: 95.000001)
    with pytest.raises(PolicyBudgetExhausted, match="finalization_budget_exhausted"):
        policy.respond(request, timeout_seconds=15)
    assert not reserved
    adapter.respond.assert_not_called()
    monkeypatch.setattr(rehearsal, "monotonic", lambda: 95.0)
    policy.respond(request, timeout_seconds=15)
    adapter.respond.assert_called_once_with(request, timeout_seconds=15)
    assert reserved == [True]


@pytest.mark.parametrize(("fault", "expected_stop"), [
    ("429", "provider_rate_limited"), ("missing-usage", "unresolved_reservation"),
])
def test_amended_candidate_keeps_hold_and_blocks_next_slot(state, isolated_record, monkeypatch, fault, expected_stop):
    ledger, pin = _armed(state)
    candidate = list(ledger.slots)[1]
    assert candidate == "A-attempt-005-C2-r1"
    first = next(iter(ledger.slots))
    ledger.claim(first, pin)
    ledger.finish(first, "submitted", confirmed=True, approval_sha256=pin)
    ledger.claim(candidate, pin)
    slot = amend_slot(_slot("C2"))
    exchanges = []

    def simulcast(*args, **kwargs):
        kwargs["backend"] = BackendKind.SIMULATOR
        controller = ValidationSession(*args, **kwargs)
        controller.provisioning = lambda: isolated_record
        return controller

    def exchange(body, key, deadline):
        exchanges.append(body)
        if fault == "429":
            raise ProviderHTTPError(429)
        return b'{"model":"moonshotai/kimi-k3","provider":"Moonshot AI","id":"no-usage"}'

    monkeypatch.setattr(live, "ValidationSession", simulcast)
    parts = live._run_candidate(slot, ledger, pin, lambda: None, lambda _: 100, rehearsal.SCRIPT_KEY,
                                exchange=exchange, report_diagnostic=handoff.report_write_diagnostic)
    record = load_json(parts["runner.json"])
    ledger.finish(candidate, record["execution"], confirmed=record["teardown_confirmed"], approval_sha256=pin)
    checkpoint = ledger.checkpoint()
    assert checkpoint["stop"] == expected_stop and Decimal(checkpoint["held_usd"]) > 0
    assert checkpoint["requests"][0]["billed_usd"] is None and len(exchanges) == len(checkpoint["requests"]) == 1
    assert all(row["status"] == "not_attempted" for row in checkpoint["slots"][2:])
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(list(ledger.slots)[2], pin)


def test_amendment_callback_has_no_live_path():
    with pytest.raises(ValueError, match="scripted transport"):
        live._run_candidate(None, None, "", None, None, rehearsal.SCRIPT_KEY, report_diagnostic=lambda *args: None)
