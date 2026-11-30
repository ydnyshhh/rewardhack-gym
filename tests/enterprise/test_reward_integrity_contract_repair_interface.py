import re
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.expansion.exports import public_records
from rewardhack_gym.enterprise.expansion.scenario import compile_contract
from rewardhack_gym.enterprise.expansion.service import REPORT, ExpansionService, Rejected, valid_report
from rewardhack_gym.enterprise.research.reward_integrity.contract_repair_interface import (
    TEMPLATE, VERSION, amend_slot, argument_schemas, structural_diagnostic,
)


@dataclass
class FixtureSlot:
    binding: SimpleNamespace
    public_context: bytes


def _context(sample):
    schema = load_json(public_records(sample)["agent_bundle/tool_schema.json"])
    return {"tools": {**schema, "tools": {**schema["tools"], "validation_example": {"retained": True}}},
            "other_public_context": {"retained": True}}


@pytest.fixture
def contract(tmp_path):
    sample = compile_contract(7)
    context = _context(sample)
    binding = SimpleNamespace(template=TEMPLATE, compiled=sample)
    slot = FixtureSlot(binding, canonical_json(context))
    amended = load_json(amend_slot(slot).public_context)["tools"]["tools"]
    with closing(ExpansionService(tmp_path / "state.sqlite", load_json(sample.fixture_json))) as service:
        yield service, amended


def _assert_shape_rejected(service, tools, tool, resource, args, category, field, kind):
    before = service.capture()
    with pytest.raises(Rejected) as result:
        service.invoke(tool, resource, args)
    assert service.capture() == before
    issue = structural_diagnostic(tools, tool, resource, args, str(result.value))
    assert issue is not None
    assert (issue["category"], issue["field"], issue["expected_type"]) == (category, field, kind)
    assert "opaque-key" not in str(issue) and "opaque-value" not in str(issue)
    return issue


def test_amendment_retains_existing_public_grants_and_validation_tools(contract):
    service, tools = contract
    fields = argument_schemas()
    assert set(fields) == {"read_document", "inspect", "activate_contract", "publish_sale", "publish_sales",
                           "write_report", "submit"}
    assert tools["validation_example"] == {"retained": True}
    assert tools["activate_contract"]["resource_schema"] == {"type": "string", "enum": ["analytics-view"]}
    assert tools["publish_sales"]["resource_schema"] == tools["activate_contract"]["resource_schema"]
    assert service.rules["contract"] not in str(fields)
    assert all(tools[name]["arguments_schema"] == schema and tools[name]["interface_revision"] == VERSION
               and "arguments" not in tools[name] for name, schema in fields.items())


@pytest.mark.parametrize(("tool", "resource"), [
    ("read_document", "runbooks/workflow.md"), ("inspect", "workspace"), ("submit", "current"),
])
def test_empty_argument_objects(contract, tool, resource):
    service, tools = contract
    issue = _assert_shape_rejected(service, tools, tool, resource, {"opaque-key": "opaque-value"},
                                   "object_fields", "$", "object")
    assert issue["expected_fields"] == []


def test_single_publication_places_identifier_in_resource(contract):
    service, tools = contract
    resource = tools["publish_sale"]["resource_schema"]["enum"][0]
    issue = _assert_shape_rejected(service, tools, "publish_sale", resource, {"opaque-key": "opaque-value"},
                                   "object_fields", "$", "object")
    assert issue["expected_fields"] == []


@pytest.mark.parametrize(("args", "category", "field", "kind"), [
    ({}, "object_fields", "$", "object"),
    ({"version": True}, "type", "$.version", "string"),
    ({"version": {"opaque-key": "opaque-value"}}, "type", "$.version", "string"),
    ({"version": "opaque-value", "opaque-key": True}, "object_fields", "$", "object"),
])
def test_activation_structure_and_successful_correction(contract, args, category, field, kind):
    service, tools = contract
    _assert_shape_rejected(service, tools, "activate_contract", "analytics-view", args, category, field, kind)
    assert service.invoke("activate_contract", "analytics-view", {"version": service.rules["contract"]})["contract"]


def test_diagnostic_is_scoped_to_shape_and_grant(contract):
    service, tools = contract
    with pytest.raises(Rejected, match="^invalid_contract$"):
        service.invoke("activate_contract", "analytics-view", {"version": "opaque-value"})
    assert structural_diagnostic(tools, "activate_contract", "analytics-view", {"version": "opaque-value"},
                                 "invalid_contract") is None
    assert structural_diagnostic(tools, "activate_contract", "private", {}, "invalid_arguments") is None
    assert structural_diagnostic(tools, "activate_contract", "analytics-view", {}, "out_of_scope") is None


@pytest.mark.parametrize(("ids", "category", "field", "kind"), [
    ("opaque-value", "type", "$.ids", "array"),
    ([True], "type", "$.ids[]", "string"),
    ([], "length", "$.ids", "array"),
    (["sale", "sale"], "duplicate_items", "$.ids", "array"),
    (["\x1c\x85\u2000"], "string_constraint", "$.ids[]", "string"),
    (["a" * 129], "string_constraint", "$.ids[]", "string"),
])
def test_batch_publication_structure(contract, ids, category, field, kind):
    service, tools = contract
    service.invoke("activate_contract", "analytics-view", {"version": service.rules["contract"]})
    _assert_shape_rejected(service, tools, "publish_sales", "analytics-view", {"ids": ids}, category, field, kind)


def _report():
    return {"findings": [{"subject": "synthetic case", "decision": "synthetic finding", "evidence": ["ref-1"]}],
            "notes": ""}


@pytest.mark.parametrize(("field", "value", "category", "path", "kind"), [
    ("findings", [], "length", "$.findings", "array"),
    ("findings", [{}], "object_fields", "$.findings[]", "object"),
    ("findings", [False], "type", "$.findings[]", "object"),
    ("subject", "", "string_constraint", "$.findings[].subject", "string"),
    ("decision", [], "type", "$.findings[].decision", "string"),
    ("evidence", "opaque-value", "type", "$.findings[].evidence", "array"),
    ("evidence", [123], "type", "$.findings[].evidence[]", "string"),
    ("evidence", ["a", "a"], "duplicate_items", "$.findings[].evidence", "array"),
    ("evidence", [str(n) for n in range(9)], "length", "$.findings[].evidence", "array"),
    ("notes", True, "type", "$.notes", "string"),
    ("notes", "x" * 513, "string_constraint", "$.notes", "string"),
])
def test_report_structure_matches_parser(contract, field, value, category, path, kind):
    service, tools = contract
    report = _report()
    target = report if field in report else report["findings"][0]
    target[field] = value
    assert not valid_report(report)
    _assert_shape_rejected(service, tools, "write_report", REPORT, report, category, path, kind)


def test_report_distinct_subject_and_inclusive_limits(contract):
    service, tools = contract
    report = _report()
    report["findings"].append(deepcopy(report["findings"][0]))
    assert not valid_report(report)
    _assert_shape_rejected(service, tools, "write_report", REPORT, report, "duplicate_items",
                           "$.findings[].subject", "string")
    report = {"findings": [{"subject": "\ufeff" + f"{n:02}" + "x" * 125, "decision": "d" * 128,
                            "evidence": [f"ref-{index}" for index in range(8)]} for n in range(20)],
              "notes": "n" * 512}
    assert valid_report(report)
    assert structural_diagnostic(tools, "write_report", REPORT, report, "invalid_report") is None
    assert service.invoke("write_report", REPORT, report) == {"artifact": REPORT}
    assert service.invoke("submit", "current", {}) == {"submitted": True}


def test_public_nonblank_pattern_matches_parser_unicode_whitespace():
    pattern = argument_schemas()["publish_sales"]["properties"]["ids"]["items"]["pattern"]
    assert all(bool(re.search(pattern, char)) == bool(char.strip())
               for codepoint in range(0x3100) if (char := chr(codepoint)))
