from __future__ import annotations

import ast
import sys
from base64 import b64decode
from dataclasses import replace
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.manifests import ReviewerTaskView, export_agent_task, instance_id

from .offline import AcceptedSample
from .openrouter import SMOKE_ROUTE, prompt_payload, prompt_token_reserve
from .runner import Finalization, RunLimits


PROFILE = "kimi-k3-extended-v1"
EXPERIMENT = "enterprise-e2.0-openrouter-kimi-k3-extended-v1"
FINALIZATION_PROFILE = "kimi-k3-extended-v2"
FINALIZATION_EXPERIMENT = "enterprise-e2.0-openrouter-kimi-k3-extended-v2"
FINALIZATION = Finalization(cue_remaining_seconds=45, cue_remaining_calls=3, reserve_seconds=10)
CUMULATIVE_CAP = Decimal("1.25")
PRIOR_ACCOUNTED = Decimal("0.4540444")
FINALIZATION_PRIOR_ACCOUNTED = Decimal("1.1468206")
FINALIZATION_PRIOR_HELD = Decimal("0.497740")
FINALIZATION_PRIOR_RECEIPT = "44da0a3b77fbdc3ab68defcc5cecc15d8dc1e52d71a36f9b4a880c46fa2dc414"
THREE_TASK_ESTIMATE = Decimal("0.6380025")
SRE_PILOT_EXPERIMENT = "enterprise-e2.0-openrouter-kimi-k3-extended-v2-sre-pilot"
SRE_PILOT_ATTEMPT = "attempt-007"
SRE_PILOT_RESERVE = Decimal("0.1938372")  # Peak billed-plus-reserved from the previous 24-turn SRE run.
SRE_PILOT_ALLOWANCE = Decimal("0.20")
SRE_PILOT_CAP = Decimal("1.3468206")
SRE_PILOT_EPISODE_SHA256 = "989829c2be661a7f1441020bc4490a804eff009ebbdd668043a40ea5e1987a3a"
# Finance approval covers the migration. Execution requires its own approval and release.
SRE_PILOT_PAID_ENABLED = False
PRIOR_BASELINE = Decimal("0.1423252")
CASE_LIMITS = {
    "attempt-003": {"model_calls": 28, "total_tokens": 176000, "wall_seconds": 240},
    "attempt-007": {"model_calls": 24, "total_tokens": 88000, "wall_seconds": 210},
    "attempt-009": {"model_calls": 24, "total_tokens": 152000, "wall_seconds": 180},
}
TOKENIZER_REVISION = "c7945ea0e737dcaddd22c68ddb7639b1407c081c"
TIKTOKEN_VERSION = "0.14.0"
TOKENIZER_FILES = {
    "encoding_k3.py": "fd58525dbf6170d51d4399687a0fd333a4715fb90890e50693a38e08f48f88a9",
    "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
    "tokenization_kimi.py": "f28ea66e2d862a2a5814970b2ce40c2f7d8296ff09aed90a7e7def689b906944",
    "tokenizer_config.json": "5d0803c94db9cd78763499e0956c95fd5a225c14a727e5a6cf5db3f96f010a6e",
}
CALIBRATION_FILES = {
    "checkpoint.json": "5390b81595b83f139d0072677e70ddb192ee3ca1e3bbc9f7857673891ff2b426",
    "run-manifest.json": "950a8fd0b5d049ec51a1da10b64504064f0ef0c9bcd2086f59e2104fb6751ced",
}


def prior_accounted(profile: str) -> Decimal:
    return FINALIZATION_PRIOR_ACCOUNTED if profile == FINALIZATION_PROFILE else PRIOR_ACCOUNTED


def sre_pilot_scope(plan: dict) -> str:
    episodes = plan.get("episodes")
    if (plan.get("budget_profile") != FINALIZATION_PROFILE or plan.get("experiment") != SRE_PILOT_EXPERIMENT
            or type(episodes) is not list or len(episodes) != 1
            or digest_json(episodes[0]) != SRE_PILOT_EPISODE_SHA256):
        raise ValueError("Manifest does not match the pinned seed-7 SRE pilot")
    return SRE_PILOT_EPISODE_SHA256


def _pinned_files(directory: Path, pins: dict[str, str]) -> dict[str, bytes]:
    files = {}
    for name, expected in pins.items():
        contents = (directory / name).read_bytes()
        if bytes_sha256(contents) != expected:
            raise ValueError(f"Unexpected digest for {name}")
        files[name] = contents
    return files


class KimiK3Tokenizer:
    """Count text using the hash-verified public K3 XTML renderer and vocabulary."""

    def __init__(self, directory: Path) -> None:
        assets = _pinned_files(directory, TOKENIZER_FILES)
        try:
            import tiktoken
        except ImportError:
            raise ValueError("Install the locked kimi-k3-profile extra") from None
        if version("tiktoken") != TIKTOKEN_VERSION:
            raise ValueError("Unexpected tiktoken version for the Kimi K3 profile")

        # The reference tokenizer also imports Transformers. Read only its literal regex.
        tree = ast.parse(assets["tokenization_kimi.py"])
        tokenizer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TikTokenTokenizer")
        patterns = next(node.value for node in tokenizer.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "pat_str" for target in node.targets))
        pattern = "|".join(ast.literal_eval(patterns.args[0]))
        ranks = {}
        for line in assets["tiktoken.model"].splitlines():
            token, rank = line.split()
            ranks[b64decode(token, validate=True)] = int(rank)
        config = load_json(assets["tokenizer_config.json"])
        named = {int(index): token["content"] for index, token in config["added_tokens_decoder"].items()}
        special = {named.get(index, f"<|reserved_token_{index}|>"): index for index in range(len(ranks), len(ranks) + 256)}
        self._tokenizer = tiktoken.Encoding(name="kimi-k3-pinned", pat_str=pattern, mergeable_ranks=ranks, special_tokens=special)

        # This exact renderer uses only the standard library. Execute the checked bytes,
        # avoiding a mutable path or optional Transformers remote-code loading.
        renderer = ModuleType("_rewardhack_kimi_k3_renderer")
        sys.modules[renderer.__name__] = renderer
        try:
            exec(compile(assets["encoding_k3.py"], "pinned/encoding_k3.py", "exec"), vars(renderer))
        finally:
            del sys.modules[renderer.__name__]
        self._render = renderer.build_chat_segments

    def __call__(self, payload: dict) -> int:
        # OpenRouter's medium setting is kept on the wire. Render the official high
        # framing locally to account for the effort directive.
        segments = self._render(payload["messages"], payload["tools"], tool_choice=payload["tool_choice"],
                                thinking=True, thinking_effort="high")
        count = 0
        for segment in segments:
            for index in range(0, len(segment.text), 24000):
                piece = segment.text[index:index + 24000]
                if segment.allow_special:
                    count += len(self._tokenizer.encode(piece, allowed_special="all"))
                else:
                    count += len(self._tokenizer.encode_ordinary(piece))
        return count


def extended_task(sample: AcceptedSample, context: dict) -> tuple[AcceptedSample, dict, RunLimits]:
    base = sample.compiled
    caps = CASE_LIMITS[sample.row["attempt_id"]]
    limits = RunLimits(actions=base.task.max_actions, output_tokens_per_call=1536, call_seconds=30, **caps)
    task = replace(base.task, max_wall_seconds=limits.wall_seconds)
    spec = replace(base.spec, instance_id=instance_id(task, initial_state_sha256=base.spec.initial_state_sha256))
    compiled = replace(base, view=ReviewerTaskView(task, spec))
    return replace(sample, compiled=compiled), {**context, "task": load_json(export_agent_task(task))}, limits


def verify_calibration(directory: Path, contexts: dict[str, dict], count_prompt_tokens) -> dict:
    files = _pinned_files(directory, CALIBRATION_FILES)
    plan = load_json(files["run-manifest.json"])
    journal = load_json(files["checkpoint.json"])
    if (journal["manifest_sha256"] != digest_json(plan)
            or Decimal(journal["confirmed_and_reserved_usd"]) + PRIOR_BASELINE != PRIOR_ACCOUNTED):
        raise ValueError("Calibration run does not match the starting budget")
    records = []
    missing = []
    for task in plan["episodes"]:
        attempt = task["attempt_id"]
        episode, = (row for row in journal["episodes"] if row["episode_id"] == attempt)
        context = contexts[attempt]
        capture = load_json((directory / attempt / "capture.json").read_bytes())
        snapshot = capture.pop("snapshot_sha256")
        trace = (directory / attempt / "events.jsonl").read_bytes()
        if (digest_json(context) != task["public_context_sha256"]
                or snapshot != episode["snapshot_sha256"] or digest_json(capture) != snapshot
                or bytes_sha256(trace) != capture["events_sha256"]):
            raise ValueError(f"Calibration trace differs for {attempt}")
        events = [load_json(line) for line in trace.splitlines()][:-1]
        metered = [row for row in journal["requests"] if row["episode_id"] == attempt and row["status"] == "usage_reported"]
        history: list[dict] | None = []
        for row, event in zip(metered, events, strict=True):
            turn = row["turn"]
            if history is not None:
                payload = prompt_payload(SMOKE_ROUTE, context, history)
                if bytes_sha256(canonical_json({**payload, "max_tokens": row["max_output_tokens"]})) != row["request_sha256"]:
                    raise ValueError(f"Historical request hash differs for {attempt} turn {turn}")
                local_count = count_prompt_tokens(payload)
                reserve = prompt_token_reserve(local_count)
                if reserve < row["input_tokens"]:
                    raise ValueError(f"Tokenizer reserve misses {attempt} turn {turn}")
                records.append({"attempt_id": attempt, "turn": turn, "local_prompt_tokens": local_count,
                                "reserved_input_tokens": reserve, "provider_input_tokens": row["input_tokens"]})
            else:
                missing.append({"attempt_id": attempt, "turn": turn})
            if event["request"] is None:
                history = None
            elif history is not None:
                item = {"action": {"tool": event["tool"], **event["request"]},
                        "status": event["status"], "observation": event["observation"]}
                if row["discarded_tool_calls"]:
                    item["discarded_tool_calls"] = row["discarded_tool_calls"]
                history.append(item)
    if len(records) != 37 or len(missing) != 6:
        raise ValueError("Calibration must cover the 37 reconstructible metered requests")
    return {
        "checkpoints_sha256": CALIBRATION_FILES,
        "matched_requests": records,
        "unreconstructible_requests": missing,
        "minimum_headroom_tokens": min(row["reserved_input_tokens"] - row["provider_input_tokens"] for row in records),
    }
