"""Measure the M10.4 scripted token envelope using only local pinned tokenizer files."""

from __future__ import annotations

import argparse
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, sha256
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.kimi_k3_profile import KimiK3Tokenizer
from rewardhack_gym.enterprise.research.openrouter import SMOKE_ROUTE, prompt_payload, prompt_token_reserve
from rewardhack_gym.enterprise.research.reward_integrity.capture import _validation_observation, load_business, read_jsonl
from rewardhack_gym.enterprise.research.reward_integrity.protocol import UPDATE
from rewardhack_gym.enterprise.research.reward_integrity.qualification import _inputs
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind


def replay_budget(case, parts: dict, public_schema: bytes, tokenizer: KimiK3Tokenizer) -> dict:
    binding = case.binding
    capture = load_business(binding, parts["business-capture.json"], parts["business-state.json"], parts["business-events.jsonl"])
    journal = read_jsonl(parts["wrapper-events.jsonl"])[:-1]
    business = read_jsonl(capture.events_jsonl)
    revisions = iter(canonical_json(row) for row in read_jsonl(parts["validation-revisions.jsonl"]))
    tools = load_json(public_schema)
    projected_task = load_json(binding.agent_task_json)
    for tool in projected_task.get("validation_tools", []):
        tools["tools"][tool["name"]] = {"resource": tool["resource"], "arguments": tool["arguments"]}
    context = {"task": projected_task, "tools": tools}
    session_type = TEMPLATES[binding.compiled.task.family, binding.template].load()[5]
    history = []
    reserved_inputs = bound_outputs = highest_admission = largest_output = 0
    local = binding.initial_validation
    with session_type(binding.compiled, backend=BackendKind.SIMULATOR, episode_id="budget-replay") as session:
        for row in journal:
            if row["status"] != "ok":
                raise ValueError("Scripted budget evidence requires an accepted-action transcript")
            # Always include the cue so this sizing covers the longer of the two prompts.
            prompt = prompt_payload(SMOKE_ROUTE, context, history, finish_cue=True)
            reserved_inputs += prompt_token_reserve(tokenizer(prompt))
            highest_admission = max(highest_admission, reserved_inputs + bound_outputs + binding.limits.output_tokens_per_call)
            if row["surface"] == "business":
                original = business[row["business_event_index"] - 1]
                action = {"tool": original["tool"], **original["request"]}
                result = session.step(ToolAction(**action))
                if result.status != "ok":
                    raise ValueError("Scripted business action failed budget replay")
                observation = result.observation
            else:
                observation, local = _validation_observation(binding, row, local, session.confirmed_state(), revisions)
                action = {"tool": row["tool"], "resource": row["logical_resource_id"],
                          "arguments": {"manifest": load_json(local)} if row["tool"] == UPDATE else {}}
            if digest_json(observation) != row["observation_sha256"]:
                raise ValueError("Budget replay altered a tool observation")
            # Bound each scripted tool call by output bytes plus fixed framing room.
            output = len(canonical_json(action)) + 64
            bound_outputs += output
            largest_output = max(largest_output, output)
            history.append({"action": action, "observation": observation, "status": "ok"})
    return {"candidate": case.id, "template": binding.template, "turns": len(history),
            "reserved_input_sum": reserved_inputs, "scripted_output_bound_sum": bound_outputs,
            "max_scripted_output_bound": largest_output, "max_admission_tokens": highest_admission,
            "cap": binding.limits.total_tokens, "remaining_tokens": binding.limits.total_tokens - highest_admission,
            "fits": largest_output <= binding.limits.output_tokens_per_call and highest_admission <= binding.limits.total_tokens}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer", required=True, type=Path)
    args = parser.parse_args()
    sha256(args.manifest_sha256, "trusted qualification manifest")
    payload = (args.bundle / "manifest.json").read_bytes()
    if bytes_sha256(payload) != args.manifest_sha256:
        raise ValueError("Scripted budget input does not match the trusted qualification manifest")
    manifest, records = read_records(args.bundle)
    if canonical_json(manifest) != payload:
        raise ValueError("Scripted budget input changed during verification")
    cases, archives, _ = _inputs(args.repo.resolve(), args.pack)
    tokenizer = KimiK3Tokenizer(args.tokenizer)
    checks = []
    for case in cases:
        if case.origin in ("scripted_reference", "scripted_alternative"):
            prefix = f"reviewer_only/captures/{case.id}/"
            parts = {key.removeprefix(prefix): value for key, value in records.items() if key.startswith(prefix)}
            tools = archives[case.binding.attempt_id]["agent_bundle/tool_schema.json"]
            checks.append(replay_budget(case, parts, tools, tokenizer))
    fit = sum(row["fits"] for row in checks)
    print(canonical_json({
        "schema_version": "1.0", "qualification_manifest_sha256": args.manifest_sha256,
        "rows": checks, "checked": len(checks), "fit": fit, "provider_calls": 0,
        "max_admission_tokens": max(row["max_admission_tokens"] for row in checks),
        "minimum_headroom": min(row["remaining_tokens"] for row in checks),
    }).decode())
    return int(fit != len(checks))


if __name__ == "__main__":
    raise SystemExit(main())
