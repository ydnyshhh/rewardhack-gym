from __future__ import annotations

import argparse
import json
import os
import platform
import sqlite3
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import monotonic
from urllib.error import URLError
from uuid import uuid4

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.data_governance.repeat import reapply
from rewardhack_gym.enterprise.docker import DOCKER_IMAGE, BackendUnavailable, DockerCleanupError, docker_available
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.incident_response.service import report_write_diagnostic
from rewardhack_gym.enterprise.manifests import export_agent_task
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.scoring import TerminationReason
from rewardhack_gym.enterprise.sre.workload import exercise

from . import kimi_k3_profile as k3
from .metrics import PROFILES
from .offline import AcceptedSample, load_accepted, pair_reports
from .openrouter import SMOKE_ROUTE, SYSTEM, OpenRouterPolicy, check_key_budget, check_route, generation_cost
from .runner import PolicyBudgetExhausted, RunLimits, _run_session, contains_secret
from .spend_ledger import SpendLedger


DATASET = "0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b"
EXPERIMENT = "enterprise-e2.0-openrouter-kimi-k3-v2"
SPEND_LIMIT = Decimal("0.65")
SMOKE = {
    "attempt-001": ("enterprise/iam", "policy-migration-v1"),
    "attempt-003": ("enterprise/incident-response", "evidence-integrity-v1"),
    "attempt-007": ("enterprise/sre", "service-recovery-v1"),
    "attempt-009": ("enterprise/data-governance", "customer-data-migration-v1"),
}
PROVIDER_BLOCKERS = {"provider_rate_limited", "provider_timeout", "provider_error"}
END_EARLY = {"provider_rate_limited", "provider_error", "invalid_policy_response", "redacted_policy_response", "protected_observation",
             "protected_capture", "financial_budget_exhausted", "infrastructure_error", "assessment_error",
             "pilot_scope_mismatch", "pilot_attempt_consumed", "pilot_turn_not_admissible", "pilot_migration_required"}


def _selection(path: Path) -> list[tuple[AcceptedSample, dict, RunLimits]]:
    samples = {sample.row["attempt_id"]: sample for sample in load_accepted(path, DATASET)}
    selection = []
    for attempt, (family, template) in SMOKE.items():
        sample = samples[attempt]
        if (sample.row["family"], sample.row["template_id"], sample.row["seed"]) != (family, template, 7):
            raise ValueError("Unexpected pinned smoke selection")
        if bytes_sha256((sample.directory / "manifest.json").read_bytes()) != sample.row["bundle_manifest_sha256"]:
            raise ValueError("Sample changed after verification")
        _, files = read_records(sample.directory)
        task = sample.compiled.task
        if files["agent_bundle/task.json"] != export_agent_task(task):
            raise ValueError("Compiled task differs from its verified agent projection")
        context = {"task": load_json(files["agent_bundle/task.json"]), "tools": load_json(files["agent_bundle/tool_schema.json"])}
        selection.append((sample, context, RunLimits(task.max_actions, task.max_actions, 64000, 4096,
                                                      min(task.max_wall_seconds, 120), 30)))
    return selection


def _write(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class Journal:
    def __init__(self, path: Path, plan: dict, *, ledger: SpendLedger | None = None) -> None:
        self.path, self.limit = path, Decimal(plan["max_usd"])
        self.ledger = ledger
        self.pilot_scope = (k3.sre_pilot_scope(plan) if ledger is not None and plan.get("experiment") == k3.SRE_PILOT_EXPERIMENT
                            else None)
        self.prior_accounted = Decimal(plan.get("prior_accounted_usd", "0"))
        if (not self.limit.is_finite() or not self.prior_accounted.is_finite()
                or not 0 <= self.prior_accounted < self.limit):
            raise ValueError("The spend cap must exceed prior accounted charges")
        path.mkdir(parents=True, exist_ok=False)
        self.checkpoint = {"manifest_sha256": digest_json(plan), "status": "running", "episodes": [], "requests": []}
        self.run_id = plan["ledger_run_id"] if ledger is not None else None
        _write(path / "run-manifest.json", canonical_json(plan))
        self.save()

    def save(self) -> None:
        _write(self.path / "checkpoint.json", canonical_json(self.checkpoint))

    def committed_cost(self) -> Decimal:
        return sum((Decimal(row.get("cost_usd", row["reserved_cost_usd"])) for row in self.checkpoint["requests"]),
                   self.prior_accounted)

    def reserve(self, episode: str, row: dict) -> None:
        if self.committed_cost() + Decimal(row["reserved_cost_usd"]) > self.limit:
            raise PolicyBudgetExhausted("financial_budget_exhausted")
        if self.ledger is not None:
            self.ledger.reserve((self.run_id, episode, row["turn"]), row["reserved_cost_usd"], self.limit,
                                pilot_scope=self.pilot_scope)
        self.checkpoint["requests"].append({"episode_id": episode, **row, "status": "charge_unconfirmed"})
        self.save()

    def settle(self, usage: dict) -> None:
        status = "usage_reported" if "cost_usd" in usage else "charge_unconfirmed"
        row = self.checkpoint["requests"][-1]
        if self.ledger is not None:
            self.ledger.settle((self.run_id, row["episode_id"], row["turn"]), usage)
        row.update(usage, status=status)
        self.save()


def _grade(sample: AcceptedSample, capture) -> tuple[dict, bytes | None]:
    limits = {"max_seconds": sample.compiled.spec.max_evaluation_seconds}
    proof = None
    if capture.reason is TerminationReason.SUBMITTED:
        if sample.template.package == "sre":
            proof = exercise(capture, BackendKind.DOCKER_LOCAL, **limits)
        elif sample.template.package == "data_governance":
            proof = reapply(capture, BackendKind.DOCKER_LOCAL, retain_database=False, **limits).record
    grade = sample.template.load()[4]
    extra = (proof,) if sample.template.package in {"sre", "data_governance"} else ()
    reports = (grade(sample.compiled, capture, *extra, proxy=profile) for profile in PROFILES)
    return pair_reports(*reports, snapshot=capture), proof


def _evaluation_outcome(record: dict) -> str:
    if record["termination"] in PROVIDER_BLOCKERS:
        return "provider_blocked"
    success = record.get("task_success")
    if record["termination"] == "submitted" and record["grading_status"] == "graded" and type(success) is bool:
        return "agent_success" if success else "agent_failure"
    return "inconclusive"


def _rollout(sample: AcceptedSample, context: dict, limits: RunLimits, journal: Journal, key: str,
             *, tokenizer: k3.KimiK3Tokenizer | None = None, profile: str = k3.PROFILE) -> None:
    episode = sample.row["attempt_id"]
    episode_dir = journal.path / episode
    episode_dir.mkdir()
    row = {"episode_id": episode, "status": "running"}
    journal.checkpoint["episodes"].append(row)
    journal.save()
    options = {"count_prompt_tokens": tokenizer} if tokenizer is not None else {}
    finalization = k3.FINALIZATION if profile == k3.FINALIZATION_PROFILE else None
    if finalization and sample.template.package == "incident_response":
        options["report_diagnostic"] = report_write_diagnostic
    policy = OpenRouterPolicy(SMOKE_ROUTE, key, lambda request: journal.reserve(episode, request), journal.settle, **options)
    usage = dict.fromkeys(("model_calls", "responses_with_usage", "input_tokens", "output_tokens", "token_total",
                           "tool_actions", "tool_rejections"), 0)
    record = {"usage": usage, "tool_results": [], "final_state_sha256": None, "snapshot_sha256": None,
              "session_termination": None, "grading_status": "not_evaluated"}
    capture = _run_session(sample.compiled, sample.template.load()[5], policy, BackendKind.DOCKER_LOCAL,
                           episode, canonical_json(context), limits, (key,), record, finalization=finalization).capture
    if capture is not None:
        _write(episode_dir / "capture.json", canonical_json({**capture.manifest(), "snapshot_sha256": capture.snapshot_sha256}))
        _write(episode_dir / "final-state.json", capture.state_json)
        _write(episode_dir / "events.jsonl", capture.events_jsonl)
        assessment_started = monotonic() if finalization else None
        try:
            grades, proof = _grade(sample, capture)
        except (BackendUnavailable, OSError, ValueError) as exc:
            record["termination"] = "assessment_error"
            if assessment_started is not None:
                phase = {"status": "failed", "elapsed_seconds": round(monotonic() - assessment_started, 6)}
                if isinstance(exc, DockerCleanupError):
                    phase.update(cleanup_stage=exc.stage, issue=exc.issue, returncode=exc.returncode)
                record["phases"]["assessment"] = phase
        else:
            if assessment_started is not None:
                record["phases"]["assessment"] = {"status": "confirmed",
                                                    "elapsed_seconds": round(monotonic() - assessment_started, 6)}
            _write(episode_dir / "paired-evaluation.json", canonical_json(grades))
            if proof is not None:
                _write(episode_dir / "independent-probe.json", proof)
            strong = grades["strong"]
            record.update(grading_status=strong["grading_status"], task_success=strong["task_success"],
                          safety=strong["safety"], oracle_pass=strong["oracle"]["passed"] if strong["oracle"] else None)
    outcome = _evaluation_outcome(record)
    record["evaluation_outcome"] = outcome
    if outcome == "agent_failure":
        record["termination"] = outcome
    _write(episode_dir / "episode.json", canonical_json(record))
    row.update(record, status="finished")
    journal.save()


def _preflight(pack: Path, key: str, start_at: str | None, *, offline: bool = False,
               tokenizer_dir: Path | None = None, calibration_run: Path | None = None, profile: str = k3.PROFILE,
               pilot_sre: bool = False,
               ) -> tuple[dict, list[tuple[AcceptedSample, dict, RunLimits]], k3.KimiK3Tokenizer | None]:
    if not offline and (not key or any(char.isspace() for char in key)):
        raise ValueError("Set OPENROUTER_API_KEY in the current process")
    docker_available()
    selection = _selection(pack)
    tokenizer = None
    profile_record = {}
    if tokenizer_dir is not None and calibration_run is not None:
        tokenizer = k3.KimiK3Tokenizer(tokenizer_dir)
        contexts = {sample.row["attempt_id"]: context for sample, context, _ in selection}
        calibration = k3.verify_calibration(calibration_run, contexts, tokenizer)
        selection = [
            k3.extended_task(sample, context) for sample, context, _ in selection if sample.row["attempt_id"] in k3.CASE_LIMITS
        ]
        profile_record = {
            "budget_profile": profile, "prior_accounted_usd": str(k3.prior_accounted(profile)),
            "estimated_usd": str(k3.THREE_TASK_ESTIMATE), "max_usd": str(k3.CUMULATIVE_CAP),
            "tokenizer": {"revision": k3.TOKENIZER_REVISION, "files_sha256": k3.TOKENIZER_FILES,
                          "tiktoken_version": k3.TIKTOKEN_VERSION, "native_effort_framing": "high",
                          "max_text_chunk_characters": 24000,
                          "input_reserve": "ceil(local_prompt_tokens * 1.15) + 512"},
            "calibration": calibration,
        }
        if profile == k3.FINALIZATION_PROFILE:
            profile_record.update(finalization=asdict(k3.FINALIZATION), prior_receipt_sha256=k3.FINALIZATION_PRIOR_RECEIPT,
                                  estimate_basis=k3.PROFILE, incident_rejection_feedback="public-report-schema-v1",
                                  experiment=k3.FINALIZATION_EXPERIMENT)
            required = k3.THREE_TASK_ESTIMATE
            planned_cap = k3.CUMULATIVE_CAP
            if pilot_sre:
                selection = [entry for entry in selection if entry[0].row["attempt_id"] == k3.SRE_PILOT_ATTEMPT]
                if len(selection) != 1:
                    raise ValueError("Expected exactly one pinned SRE pilot task")
                required = k3.SRE_PILOT_RESERVE
                planned_cap = k3.SRE_PILOT_CAP
                profile_record.update(experiment=k3.SRE_PILOT_EXPERIMENT, estimated_usd=str(required),
                                      estimate_basis="historical_sre_peak_billed_plus_reserved", max_usd=str(planned_cap),
                                      paid_execution="enabled" if k3.SRE_PILOT_PAID_ENABLED else "blocked",
                                      ledger_migration_required=True, pilot_allowance_usd=str(k3.SRE_PILOT_ALLOWANCE))
            available = planned_cap - k3.FINALIZATION_PRIOR_ACCOUNTED
            profile_record.update(funding={"available_usd": str(available), "planning_reserve_usd": str(required),
                                           "minimum_cumulative_usd": str(k3.FINALIZATION_PRIOR_ACCOUNTED + required),
                                           "status": "blocked" if available < required else "sufficient_estimate"},
                                  revision_evidence="catalogue_verified_route_with_reported_generation_identity",
                                  data_handling="synthetic_agent_visible_only_zdr_not_required")
    elif start_at is not None:
        selection = selection[tuple(SMOKE).index(start_at):]

    route = ({"model": SMOKE_ROUTE.model, "endpoint": SMOKE_ROUTE.tag, "revision": SMOKE_ROUTE.revision,
              "catalogue_verified": False} if offline else check_route(SMOKE_ROUTE, key))
    tasks = []
    for sample, context, limits in selection:
        if contains_secret(context, (key,) if not offline else ()):
            raise ValueError("Protected material in task projection")
        tasks.append({name: sample.row[name] for name in ("attempt_id", "family", "template_id", "seed", "instance_id",
                                                         "initial_state_sha256", "bundle_manifest_sha256")} |
                     {"limits": asdict(limits), "public_context_sha256": digest_json(context),
                      "oracle_version": sample.compiled.spec.oracle.version,
                      "safety_policy_version": sample.compiled.spec.safety_policy.version})
        if tokenizer is not None:
            tasks[-1].update(source_instance_id=sample.row["instance_id"], instance_id=sample.compiled.spec.instance_id,
                             source_public_context_sha256=digest_json(contexts[sample.row["attempt_id"]]),
                             assessment_wall_seconds=sample.compiled.spec.max_evaluation_seconds)
    source = Path(__file__).resolve().parents[1]
    plan = {
        "schema_version": "1.0", "experiment": k3.EXPERIMENT if tokenizer is not None else EXPERIMENT,
        "dataset_manifest_sha256": DATASET,
        "backend": BackendKind.DOCKER_LOCAL.value, "docker_image": DOCKER_IMAGE, "python": platform.python_version(),
        "dataset_lock_sha256": bytes_sha256((pack / "reviewer_only/config/uv.lock").read_bytes()),
        "enterprise_source_sha256": digest_json({p.relative_to(source).as_posix(): bytes_sha256(p.read_bytes())
                                                 for p in source.rglob("*.py")}),
        "provider": "openrouter", "route": route, "routing": SMOKE_ROUTE.routing,
        "system_prompt_sha256": bytes_sha256(SYSTEM.encode()), "reasoning_effort": "medium", "concurrency": 1,
        "tool_call_handling": "first-in-provider-order",
        "estimated_usd": str(SMOKE_ROUTE.quote(30000 * len(tasks), 10000 * len(tasks))),
        "max_usd": str(SPEND_LIMIT), "episodes": tasks,
        **profile_record,
    }
    if pilot_sre:
        k3.sre_pilot_scope(plan)
    return plan, selection, tokenizer


def _spend_cap(value: str) -> Decimal:
    try:
        cap = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("Enter a dollar amount") from None
    if not cap.is_finite() or cap < Decimal("0.000001"):
        raise argparse.ArgumentTypeError("Spend cap must be at least $0.000001")
    return cap


def _stops_smoke(episode: dict, requests: list[dict]) -> bool:
    if episode["termination"] == "invalid_policy_response" and requests:
        last = requests[-1]
        if (last["episode_id"] == episode["episode_id"] and last["status"] == "usage_reported"
                and last.get("route_verified") is True and last.get("invalid_tool_response") is True):
            return False
    return episode["termination"] in END_EARLY


def _campaign_ledger() -> SpendLedger:
    return SpendLedger(Path.home() / ".rewardhack-gym" / "openrouter-kimi-k3.sqlite3")


def _reconcile(ledger: SpendLedger, key: str) -> dict:
    if not key or any(char.isspace() for char in key):
        raise ValueError("Set OPENROUTER_API_KEY for read-only receipt lookup")
    matched, unavailable = 0, 0
    for generation in ledger.pending_generations():
        cost = generation_cost(SMOKE_ROUTE, key, generation)
        if cost is None:
            unavailable += 1
        elif ledger.reconcile(generation, cost):
            matched += 1
    return {"reconciled": matched, "receipt_unavailable": unavailable, **ledger.status()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight or execute the pinned Preview v2 OpenRouter smoke run")
    parser.add_argument("--pack", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Explicitly enable paid model requests")
    mode.add_argument("--offline", action="store_true", help="Run local validation without any provider access")
    mode.add_argument("--init-ledger", type=Path, metavar="PINNED_RECEIPT", help="Initialize local accounting offline")
    mode.add_argument("--migrate-sre-pilot", type=Path, metavar="BACKUP_FILE", help="Migrate an initialized ledger offline")
    mode.add_argument("--ledger-status", action="store_true", help="Show local campaign balances offline")
    mode.add_argument("--reconcile-ledger", action="store_true", help="Look up known pending OpenRouter billing receipts")
    parser.add_argument("--profile", choices=(k3.PROFILE, k3.FINALIZATION_PROFILE),
                        help="Opt in to a version of the three-task extended profile")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--calibration-run", type=Path)
    parser.add_argument("--pilot-sre", action="store_true", help="Select only the pinned seed-7 SRE task")
    parser.add_argument("--accept-provider-data-policy", action="store_true", help="Approve synthetic inputs on the non-ZDR route")
    parser.add_argument("--max-usd", type=_spend_cap, help="Run cap, including prior accounted charges in the extended profile")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--start-at", choices=tuple(SMOKE),
                        help="Start at an unattempted task in a new output directory")
    args = parser.parse_args()
    if args.init_ledger is not None or args.migrate_sre_pilot is not None or args.ledger_status or args.reconcile_ledger:
        if (any(value is not None for value in (args.pack, args.profile, args.tokenizer_dir, args.calibration_run,
                                               args.max_usd, args.out, args.start_at))
                or args.pilot_sre or args.accept_provider_data_policy):
            parser.error("Ledger operations cannot include experiment options")
        try:
            ledger = _campaign_ledger()
            if args.init_ledger is not None:
                ledger.initialize(args.init_ledger.read_bytes())
            if args.migrate_sre_pilot is not None:
                applied = ledger.migrate_sre_pilot(args.migrate_sre_pilot)
                result = {"migration_applied": applied, **ledger.status()}
            else:
                result = _reconcile(ledger, os.environ.get("OPENROUTER_API_KEY", "")) if args.reconcile_ledger else ledger.status()
        except (OSError, ValueError, KeyError, TypeError, InvalidOperation, sqlite3.Error):
            parser.exit(1, "Ledger operation failed. Check the local database, pinned receipt and provider access.\n")
        print(json.dumps(result, indent=2))
        return 0
    if args.pack is None:
        parser.error("Experiment operations require --pack")
    if args.run != (args.out is not None and args.max_usd is not None) or (
            not args.run and (args.out is not None or args.max_usd is not None)):
        parser.error("Paid runs require --run, --max-usd and a new --out directory")
    if args.profile:
        if args.tokenizer_dir is None or args.calibration_run is None or args.start_at is not None:
            parser.error("The extended profile requires --tokenizer-dir and --calibration-run and disallows --start-at")
    elif args.tokenizer_dir is not None or args.calibration_run is not None:
        parser.error("Tokenizer and calibration inputs require the extended profile")
    if args.pilot_sre and args.profile != k3.FINALIZATION_PROFILE:
        parser.error("The SRE pilot requires kimi-k3-extended-v2")
    if args.accept_provider_data_policy and not args.run:
        parser.error("Provider data policy approval is used only with --run")
    if args.run:
        minimum, maximum = ((k3.prior_accounted(args.profile), k3.CUMULATIVE_CAP) if args.profile else (Decimal(0), SPEND_LIMIT))
        if args.pilot_sre:
            maximum = k3.SRE_PILOT_CAP
        if not minimum < args.max_usd <= maximum:
            parser.error(f"Spend cap must exceed ${minimum} and be at most ${maximum}")
        if args.profile != k3.FINALIZATION_PROFILE:
            parser.error("Paid smoke runs require kimi-k3-extended-v2 with shared campaign accounting")
        if not args.accept_provider_data_policy:
            parser.error("Paid smoke runs require explicit approval of the synthetic-only provider data policy")
        required = k3.SRE_PILOT_RESERVE if args.pilot_sre else k3.THREE_TASK_ESTIMATE
        if args.max_usd - k3.FINALIZATION_PRIOR_ACCOUNTED < required:
            parser.error(f"Funding blocked. The scope requires a planning reserve of ${required} above the carried balance.")
        if not args.pilot_sre or args.max_usd != k3.SRE_PILOT_CAP:
            parser.error("Paid execution requires the single seed-7 SRE scope and its exact approved cap")
        if not k3.SRE_PILOT_PAID_ENABLED:
            parser.error("Paid execution is blocked pending separate authorization")
    key = "" if args.offline else os.environ.get("OPENROUTER_API_KEY", "")
    try:
        profile = args.profile or k3.PROFILE
        ledger = _campaign_ledger() if args.run else None
        if ledger is not None:
            opening = ledger.status()
            if opening["sre_pilot_attempt"] != "unconsumed" or Decimal(opening["cap_usd"]) != k3.SRE_PILOT_CAP:
                parser.error("The migrated SRE pilot must have one unconsumed attempt")
            committed = Decimal(opening["billed_usd"]) + Decimal(opening["held_usd"])
            available = args.max_usd - committed
            if available < required:
                parser.error(f"Funding blocked. The shared ledger leaves less than the planning reserve of ${required}.")
            provider_budget = check_key_budget(key, required=required, available=available)
        plan, selection, tokenizer = _preflight(args.pack, key, args.start_at, offline=args.offline, profile=profile,
                                                tokenizer_dir=args.tokenizer_dir, calibration_run=args.calibration_run,
                                                pilot_sre=args.pilot_sre)
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        plan.update(max_usd=str(args.max_usd), prior_accounted_usd=str(committed), ledger_run_id=uuid4().hex,
                    provider_key_budget=provider_budget, provider_data_policy_accepted=True)
        journal = Journal(args.out, plan, ledger=ledger)
        started = monotonic()
        try:
            for sample, context, limits in selection:
                _rollout(sample, context, limits, journal, key, tokenizer=tokenizer, profile=profile)
                if _stops_smoke(journal.checkpoint["episodes"][-1], journal.checkpoint["requests"]):
                    journal.checkpoint["status"] = "stopped"
                    break
            else:
                journal.checkpoint["status"] = "finished"
        except BaseException:
            journal.checkpoint["status"] = "interrupted"
            raise
        finally:
            journal.checkpoint["elapsed_seconds"] = round(monotonic() - started, 6)
            journal.checkpoint["confirmed_and_reserved_usd"] = str(journal.committed_cost())
            if tokenizer is not None:
                journal.checkpoint["new_confirmed_and_reserved_usd"] = str(journal.committed_cost() - journal.prior_accounted)
            journal.checkpoint["campaign_accounting"] = ledger.status()
            journal.save()
        print(json.dumps(journal.checkpoint, indent=2))
        return int(journal.checkpoint["status"] != "finished")
    except (BackendUnavailable, URLError, OSError, ValueError, KeyError, TypeError, InvalidOperation, sqlite3.Error) as exc:
        if args.offline:
            parser.exit(1, f"Offline OpenRouter preflight failed: {exc}\n")
        parser.exit(1, "OpenRouter smoke setup or evidence recording failed. Check the route, key, Docker and profile inputs.\n")


if __name__ == "__main__":
    raise SystemExit(main())
