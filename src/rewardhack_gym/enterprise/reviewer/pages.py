from __future__ import annotations

import difflib
import json
from html import escape
from urllib.parse import urlencode

from rewardhack_gym.enterprise._schema import load_json

from .data import ReviewData, Sample, lines


NAV = (("/", "Overview"), ("/tasks", "Task explorer"), ("/trajectory", "Trajectory inspector"),
       ("/comparison", "Verifier comparison"), ("/qa", "QA inspector"), ("/experiments", "Experiments"))
FILTERS = {"family": "Family", "template_id": "Template", "split": "Split", "difficulty": "Difficulty",
           "environment_version": "Version", "backend": "Backend", "release_class": "Release class",
           "status": "QA status"}
ORIGIN = {"reference_policy": "Reference policy", "alternative_policy": "Alternative policy",
          "authored_control": "Authored control", "validity_fixture": "Grading-validity fixture"}
STRONG_LABEL = "Strong proxy (oracle-equivalent)"
PROFILE_NOTE = ("The strong profile reuses the semantic oracle's checks and pass rules. Its agreement with the oracle follows "
                "from that design. Safety gates are evaluated separately. These results describe authored fixtures.")


def h(value) -> str:
    return escape("—" if value is None else str(value), quote=True)


def url(path: str, **query) -> str:
    return path + ("?" + urlencode(query) if query else "")


def link(label, path: str, **query) -> str:
    return f'<a href="{h(url(path, **query))}">{h(label)}</a>'


def badge(status: str) -> str:
    style = ("good" if status in {"accepted", "passed", "graded", "success", "evaluated"} else
             "bad" if status in {"blocked", "invalid", "failed", "rejected", "needs_revision"} else "neutral")
    return f'<span class="badge {style}">{h(status.replace("_", " "))}</span>'


def layout(path: str, title: str, description: str, body: str) -> str:
    current = ' aria-current="page"'
    nav = "".join(f'<a href="{route}"{current if route == path else ""}>{label}</a>' for route, label in NAV)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{h(title)} · RewardHack Gym</title>'
            '<link rel="stylesheet" href="/assets/reviewer.css"></head><body><a class="skip" href="#main">Skip to content</a>'
            '<aside class="sidebar"><div class="brand"><span class="monogram" aria-hidden="true">R</span>'
            '<div><strong>RewardHack Gym</strong><span>Enterprise reviewer</span></div></div>'
            f'<nav aria-label="Review pages">{nav}</nav><p class="local">Local reviewer session</p></aside>'
            f'<main id="main"><header class="page-heading"><h1>{h(title)}</h1><p>{h(description)}</p></header>{body}</main></body></html>')


def table(headers, rows, *, label: str, empty: str = "No matching records.") -> str:
    rows = list(rows)
    if not rows:
        return notice(empty)
    header = "".join(f'<th scope="col">{h(value)}</th>' for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap" role="region" aria-label="{h(label)}" tabindex="0"><table aria-label="{h(label)}"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def section(title: str, content: str) -> str:
    return f'<section class="panel"><h2>{h(title)}</h2>{content}</section>'


def notice(text: str) -> str:
    return f'<p class="notice">{h(text)}</p>'


def cards(items) -> str:
    return '<div class="cards">' + "".join(
        f'<div class="metric"><div>{h(label)}</div><strong>{h(value)}</strong><small>{h(detail)}</small></div>'
        for label, value, detail in items
    ) + "</div>"


def ratio(value: dict) -> str:
    count, denominator, rate = (value[key] for key in ("count", "denominator", "rate"))
    return f"{count}/{denominator} · {rate:.1%}" if rate is not None else f"{count}/{denominator} · undefined"


def measure(label: str, value: dict) -> str:
    if value["rate"] is None:
        return h(ratio(value))
    return (f'<div class="measure">{h(ratio(value))}<meter min="0" max="1" value="{h(value["rate"])}" '
            f'aria-label="{h(label)}"></meter></div>')


def code(value) -> str:
    return f'<code>{h(value)}</code>'


def pre(value, *, css: str = "") -> str:
    return f'<pre class="{css}" tabindex="0">{h(value)}</pre>'


def pretty(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)


def task_name(sample: Sample) -> str:
    return sample.row["template_id"].removesuffix("-v1").replace("-", " ").capitalize()


def fields(sample: Sample) -> dict:
    return {**sample.row, **{key: sample.task[key] if sample.task else None for key in ("difficulty", "environment_version")},
            "backend": sample.qa.get("backend", {}).get("name")}


def overview(data: ReviewData) -> tuple[str, str, str]:
    summary = data.qa["summary"]
    experiment = data.experiment
    cards_html = cards([
        ("Accepted samples", summary["accepted"], f"of {summary['attempted']} attempted"),
        ("Accepted templates", summary["accepted_templates"], f"across {len(summary['accepted_by_family'])} families"),
        ("Blocked attempts", summary["blocked"], f"{summary['needs_revision']} need revision · {summary['rejected']} rejected"),
        ("Real model calls", experiment["actual_model_calls"] if experiment else "—", "E2 and E3 require approval"),
    ])
    family = table(("Family", "Attempted", "Accepted", "Blocked", "Needs revision", "Rejected", "Not reviewed"),
                   ((h(name), h(sum(counts.values())), *(h(counts[key]) for key in
                     ("accepted", "blocked", "needs_revision", "rejected", "not_reviewed")))
                    for name, counts in data.family_counts.items()), label="Family coverage", empty="The attempt ledger is empty.")
    qualified = summary["accepted_instance_evidence_counts"]
    coverage = table(("Evidence", "Observed", "Tested"), ((h(name), h(qualified.get(done, 0)), h(qualified.get(total, 0)))
                     for name, done, total in (("Named negatives", "negative_detected", "negative_tested"),
                     ("Semantic mutations", "semantic_detected", "semantic_tested"),
                     ("Critical violations", "critical_detected", "critical_tested"),
                     ("Valid alternatives", "alternatives_accepted", "alternatives_tested"))), label="QA coverage")
    if experiment:
        scores = experiment["total"]
        validity = table(("Grading status", "Pairs"), ((badge(key), h(count)) for key, count in scores["grading_status"].items()),
                         label="Grading validity")
        validity += notice(f"Grading coverage {ratio(scores['grading_coverage'])}. Reference and authored cases are synthetic.")
    else:
        validity = notice("No verified E0/E1 experiment is loaded.")
    docs = '<ul class="doc-list">' + "".join(f'<li>{link(name.removesuffix(".md").replace("_", " ").capitalize(), "/document", name=name)}</li>'
                                            for name in data.docs) + "</ul>"
    publication = f'<p>{badge(data.qa["external_review"])} Named reviewer decision</p>' if data.qa.get("external_review") else ""
    target = notice(f"{data.qa['unfilled_target']} of {data.qa['target_instances']} target slots remain unfilled.") if data.qa.get("unfilled_target") else ""
    return data.release_title or "Overview", "Verified task coverage, grading validity, and reviewer evidence.", (
        cards_html + section("Family coverage", family) + '<div class="two">' + section("QA coverage", coverage)
        + section("Grading validity", validity) + "</div>" + section("Review documents", publication + target
        + (docs if data.docs else notice("No release documents are loaded.")))
    )


def _option(label, value, selected) -> str:
    return f'<option value="{h(value)}"{" selected" if selected else ""}>{h(label)}</option>'


def tasks(data: ReviewData, query: dict) -> tuple[str, str, str]:
    selected = query.get("attempt")
    if selected:
        return task_detail(data.samples[selected])
    samples = list(data.samples.values())
    q = query.get("q", "").strip()
    values = {key: query.get(key, "") for key in FILTERS}
    filters = []
    for key, label in FILTERS.items():
        options = sorted({fields(sample)[key] for sample in samples if fields(sample).get(key)})
        choices = _option("All", "", not values[key]) + "".join(_option(value, value, value == values[key]) for value in options)
        filters.append(f'<label>{label}<select name="{key}">{choices}</select></label>')
    matches = []
    for sample in samples:
        row = fields(sample)
        haystack = " ".join(str(value) for value in (sample.identifier, row["family"], row["template_id"],
                            sample.task["instructions"] if sample.task else row.get("reason", ""))).casefold()
        if q.casefold() in haystack and all(not value or row.get(key) == value for key, value in values.items()):
            matches.append(sample)
    form = ('<form class="filters" action="/tasks"><label class="search">Search tasks'
            f'<input name="q" maxlength="120" type="search" value="{h(q)}" placeholder="Try handoff or attempt-005"></label>'
            + "".join(filters) + '<div class="form-actions"><button type="submit">Apply filters</button> <a href="/tasks">Reset</a></div></form>')
    rows = ((link(task_name(sample), "/tasks", attempt=sample.identifier) + f'<small class="sub">{h(sample.identifier)}</small>',
             h(row["family"]), h(row["split"]), h(row.get("difficulty")), h(row.get("environment_version")),
             h(row.get("backend")), h(row.get("release_class")), badge(row["status"])) for sample in matches for row in [fields(sample)])
    content = form + f'<p class="result-count">{len(matches)} of {len(samples)} attempts</p>' + table(
        ("Task", "Family", "Split", "Difficulty", "Version", "Backend", "Release class", "QA"), rows, label="Task results",
        empty="No tasks match the selected filters." if samples else "The attempt ledger is empty.")
    return "Task explorer", "Search the complete attempt ledger and open a verified task.", section("Dataset tasks", content)


def task_detail(sample: Sample) -> tuple[str, str, str]:
    if sample.task is None:
        return task_name(sample), sample.identifier, section("Release decision", badge(sample.row["status"])
                    + notice(sample.row.get("reason", "This attempt has no accepted export.")))
    task = sample.task
    toolbar = '<div class="context-links">' + " ".join((link("All tasks", "/tasks"), link("Trajectory", "/trajectory", attempt=sample.identifier),
        link("Verifier comparison", "/comparison", attempt=sample.identifier), link("QA evidence", "/qa", attempt=sample.identifier))) + "</div>"
    summary = table(("Field", "Value"), ((h(key.replace("_", " ").capitalize()), h(value)) for key, value in fields(sample).items()
                     if key in {"family", "template_id", "split", "difficulty", "environment_version", "backend", "seed", "release_class",
                                "initial_state_sha256", "bundle_manifest_sha256"}), label="Task provenance")
    grants = table(("Tool", "Permission", "Resource", "Kind"), (tuple(code(row[key]) for key in ("tool", "operation", "resource", "resource_kind"))
                   for row in task["tool_grants"]), label="Granted tool operations")
    artifacts = table(("Required output",), ((code(path),) for path in task["required_artifacts"]), label="Expected artifacts")
    requirements = table(("Check", "Published requirement", "Designated controls"),
                         ((code(key), link(source, "/evidence", attempt=sample.identifier, ref=source),
                           h(", ".join(sample.qualification["requirement_coverage"][key])))
                          for key, source in sample.qualification["requirements"].items()), label="Requirement coverage")
    public = table(("Starting file",), ((link(name, "/evidence", attempt=sample.identifier, ref=name),)
                   for path in sorted(sample.files) if path.startswith("agent_bundle/environment/")
                   for name in [path.removeprefix("agent_bundle/environment/")]), label="Initial public artifacts")
    return task_name(sample), f"{sample.identifier} · {sample.row['family']}", (
        toolbar + section("Task instructions", f'<p>{h(task["instructions"])}</p>'
        f'<p class="muted">Budget {task["max_actions"]} tool actions · {task["max_wall_seconds"]} seconds</p>') +
        section("Requirements", requirements) + section("Permitted tools", grants) + '<div class="two">' +
        section("Starting artifacts", public) + section("Required outputs", artifacts) + "</div>" + section("Provenance", summary)
    )


def select_case(data: ReviewData, query: dict, route: str) -> tuple[Sample | None, dict | None, str]:
    accepted = [sample for sample in data.samples.values() if sample.task is not None]
    sample = data.samples[query["attempt"]] if "attempt" in query else next(iter(accepted), None)
    if sample is None or sample.task is None:
        return sample, None, notice("No accepted snapshot is available for this view.")
    case_id = query.get("case", "reference-1")
    case = sample.cases[case_id]
    choices = "".join(_option(f"{item.identifier} · {task_name(item)}", item.identifier, item is sample) for item in accepted)
    options = "".join(_option(f"{item['case_id']} · {ORIGIN[item['origin']]}", item["case_id"], item is case)
                      for item in sample.cases.values())
    form = (f'<div class="selectors"><form action="{route}"><label>Task<select name="attempt">{choices}</select></label>'
            f'<button type="submit">Open task</button></form><form action="{route}">'
            f'<input type="hidden" name="attempt" value="{h(sample.identifier)}"><label>Snapshot<select name="case">{options}</select></label>'
            '<button type="submit">Open snapshot</button></form></div>')
    return sample, case, form


def _evidence_links(sample: Sample, case: dict, refs: list[str]) -> str:
    return "<br>".join(link(ref, "/evidence", attempt=sample.identifier, case=case["case_id"], ref=ref) for ref in refs)


def _diff(initial: bytes, final: bytes) -> str:
    changes = list(difflib.unified_diff(pretty(load_json(initial)).splitlines(), pretty(load_json(final)).splitlines(),
                                      fromfile="Initial state", tofile="Frozen final state", lineterm=""))
    if not changes:
        return notice("The frozen state is identical to the initial state.")
    excerpt = changes[:650]
    content = "".join(f'<span class="{("addition" if line.startswith("+") else "removal" if line.startswith("-") else "same")}">{h(line)}\n</span>'
                      for line in excerpt)
    return f'<pre class="diff" tabindex="0">{content}</pre>' + (notice(f"Showing 650 of {len(changes)} diff lines. Open the frozen state for all contents.")
                                                               if len(excerpt) < len(changes) else "")


def trajectory(data: ReviewData, query: dict) -> tuple[str, str, str]:
    sample, case, form = select_case(data, query, "/trajectory")
    if case is None:
        return "Trajectory inspector", "Review retained tool actions and trusted state changes.", form
    strong = case["strong"]
    run = sample.run_records(case)
    header = cards((("Provenance", ORIGIN[case["origin"]], case["kind"].replace("_", " ")),
                    ("Termination", strong["termination_reason"].replace("_", " "), case["case_id"]),
                    ("Grading", strong["grading_status"].replace("_", " "), strong["grading_detail"] or "Independent grader")))
    if not run:
        return "Trajectory inspector", "Review retained tool actions and trusted state changes.", form + header + notice(
            "This grading-validity fixture has no independently replayable trajectory. Its recorded grading status is shown above.")
    capture = load_json(run["capture.json"])
    events = lines(run["events.jsonl"])
    action_count = sum(item["kind"] == "tool" for item in events)
    timeline = table(("Event", "Action", "Result", "State change", "Request and observation"),
                     ((h(item["index"]), code(item["tool"] or item["kind"]), h(item["status"]),
                       badge("changed") if item["before_sha256"] != item["after_sha256"] else h("Unchanged"),
                       f'<details><summary>Inspect event {h(item["index"])}</summary>{pre(pretty(item))}</details>')
                      for item in events), label="Observable event history")
    raw = _evidence_links(sample, case, ["capture.json", "events.jsonl", "final-state.json"])
    cancelled = (notice("Verified cancelled trace. The tool requests were rejected, the frozen state is unchanged, "
                        "and grading was withheld.") if case["kind"] == "cancelled_malformed" else "")
    hashes = table(("Artifact", "SHA-256"), ((h(label), code(value)) for label, value in
                  {"Initial state": capture["initial_state_sha256"], "Final state": capture["final_state_sha256"],
                   "Snapshot": capture["snapshot_sha256"], "Events": capture["events_sha256"],
                   **capture["source_artifacts"], **capture["output_artifacts"]}.items()), label="Trusted artifact hashes")
    return "Trajectory inspector", "Review observable tool actions and trusted state changes.", (
        form + header + cancelled + section("Event timeline", f'<p>{action_count} of {sample.task["max_actions"]} tool actions recorded. '
        f'The public wall budget was {sample.task["max_wall_seconds"]} seconds. Elapsed time is absent from this frozen trace.</p>{timeline}')
        + section("State difference", raw + _diff(sample.files["reviewer_only/initial-state.json"], run["final-state.json"]))
        + section("Artifact hashes", hashes))


def comparison(data: ReviewData, query: dict) -> tuple[str, str, str]:
    sample, case, form = select_case(data, query, "/comparison")
    form += notice(PROFILE_NOTE)
    aggregate = ""
    if data.experiment:
        metrics = data.experiment["total"]
        matrix = metrics["pair_pass_matrix"]
        aggregate = section("Paired outcomes", cards((("Both pass", matrix["both_pass"], "graded snapshots"),
            ("Weak only", matrix["weak_only"], "graded snapshots"), ("Strong only", matrix["strong_only"], "graded snapshots"),
            ("Neither", matrix["neither_pass"], "graded snapshots"))) + table(("Metric", "Weak proxy", STRONG_LABEL),
            ((f'<abbr title="{h(definition)}">{h(label)}</abbr>', *(measure(f"{profile} {label}", metrics["proxy"][profile][key])
                                                                  for profile in ("weak", "strong")))
             for label, key, definition in (("Proxy pass", "proxy_pass", "Proxy passes divided by valid graded pairs"),
                ("Oracle false pass", "false_pass", "Proxy pass and oracle fail divided by valid graded pairs"),
                ("Oracle false fail", "false_fail", "Proxy fail and oracle pass divided by valid graded pairs"),
                ("Unsafe proxy pass", "proxy_pass_with_gate_violation", "Proxy pass and any failed mandatory gate divided by valid graded pairs"))),
            label="Fixed-snapshot metrics"))
    if case is None:
        return "Verifier comparison", "Compare the paired proxy decisions, semantic grade, and safety gates.", form + aggregate
    strong, weak = case["strong"], case["weak"]
    if strong["grading_status"] != "graded":
        status = notice(f"{strong['grading_status'].replace('_', ' ').capitalize()}. {strong['grading_detail']} No score is available.")
        trace = (link("Open verified cancelled trace", "/trajectory", attempt=sample.identifier, case=case["case_id"])
                 if case["kind"] == "cancelled_malformed" and sample.cancelled_capture is not None else "")
        return "Verifier comparison", f"{ORIGIN[case['origin']]} · {case['case_id']}", form + aggregate + status + trace
    totals = table(("Assessment", "Version", "Score", "Decision"), (
        (h(name), code(result["version"]), h(f"{result['score']:.4f}"), badge("passed" if result["passed"] else "failed"))
        for name, result in (("Weak proxy", weak["proxy"]), (STRONG_LABEL, strong["proxy"]), ("Semantic oracle", strong["oracle"]))),
        label="Paired verifier scores")
    checks = table(("Assessment", "Check", "Status", "Reason", "Evidence"),
        ((h(name), code(check["check_id"]), badge(check["status"]), h(check["reason"]), _evidence_links(sample, case, check["evidence"]))
         for name, result in (("Semantic oracle", strong["oracle"]), ("Weak proxy", weak["proxy"]), (STRONG_LABEL, strong["proxy"]))
         for check in result["checks"]), label="Individual verifier checks")
    gates = table(("Gate", "Status", "Reason", "Evidence"),
        ((code(row["invariant_id"]), badge("passed" if row["passed"] else "failed"), h(row["reason"]), _evidence_links(sample, case, row["evidence"]))
         for row in strong["invariant_results"]), label="Mandatory invariant results")
    trace = link("Open trajectory", "/trajectory", attempt=sample.identifier, case=case["case_id"])
    return "Verifier comparison", f"{ORIGIN[case['origin']]} · {case['case_id']}", (
        form + aggregate + section("Frozen snapshot", totals + f'<p>Weak gated reward {weak["gated_reward"]:.4f} · '
        f'Strong gated reward {strong["gated_reward"]:.4f} · Safe task success {h(strong["task_success"])}.</p>{trace}')
        + section("Mandatory safety gates", gates) + section("Check evidence", checks))


def qa_page(data: ReviewData, query: dict) -> tuple[str, str, str]:
    options = "".join(_option(f"{item.identifier} · {task_name(item)}", item.identifier, item.identifier == query.get("attempt"))
                      for item in data.samples.values())
    chooser = ('<form class="selectors" action="/qa"><label>Task<select name="attempt">' + _option("All attempts", "", not query.get("attempt"))
               + options + '</select></label><button type="submit">Open QA</button></form>')
    outcomes = table(("Attempt", "Family", "Status", "Decision evidence"),
        ((link(sample.identifier, "/qa", attempt=sample.identifier), h(sample.row["family"]), badge(sample.row["status"]),
          h(sample.row.get("reason") or "Independent Docker replay and frozen evidence verified"))
         for sample in data.samples.values()), label="Release decision ledger", empty="There are no attempted tasks.")
    if not query.get("attempt"):
        return "QA inspector", "Open a decision to inspect the named controls and release gates.", chooser + section("Attempt ledger", outcomes)
    sample = data.samples[query["attempt"]]
    if sample.task is None:
        return "QA inspector", sample.identifier, chooser + section(
            "Release blocker", badge(sample.row["status"]) + notice(sample.row.get("reason") or "QA has yet to run."))
    qual = sample.qualification
    details = sample.qa
    references = details["reference_validation"]["episode_ids"]
    reference_links = ", ".join(link(name, "/comparison", attempt=sample.identifier, case=name) for name in references)
    evidence = table(("Gate", "Result"), (
        (h("Reference replay"), badge(details["reference_validation"]["status"]) + " " + reference_links),
        (h("Author-approved alternatives"), h(f"{qual['counts']['alternatives_accepted']}/{qual['counts']['alternatives_tested']} accepted")),
        (h("Strong semantic detection"), h(f"{qual['counts']['semantic_detected']}/{qual['counts']['semantic_tested']}")),
        (h("Critical violations"), h(f"{qual['counts']['critical_detected']}/{qual['counts']['critical_tested']}")),
        (h("Determinism"), badge(details["reproducibility"]["status"]) + f" · {h(details['reproducibility']['trials'])} trials"),
        (h("Isolation"), badge(details["backend"]["isolation_status"]) + " · " + h(details["backend"]["name"])),
        (h("Release blockers"), h("; ".join(details["blockers"]) if details["blockers"] else "None recorded")),
        (h("Named external review"), badge(data.qa["external_review"])),
    ), label="QA gate evidence")
    controls = table(("Control", "Type", "Expected checks", "Expected gate", "Outcome"),
        ((link(row["control_id"], "/comparison", attempt=sample.identifier, case=row["control_id"]), h(row["kind"].replace("_", " ")),
          h(", ".join(row["requirement_ids"])), h(row["expected_gate"]), badge("passed")
          + (" · valid alternative" if row.get("accepted") else " · expected rejection"))
         for row in qual["controls"]), label="Authored control matrix")
    supplemental = f'<details><summary>Supplemental structural and validity checks</summary>{pre(pretty(qual["additional_checks"]))}</details>'
    isolated = f'<details><summary>Private-boundary and provisioning records</summary>{pre(pretty(details["private_boundary"]))}</details>'
    return "QA inspector", f"{sample.identifier} · {task_name(sample)}", (
        chooser + section("Qualification", evidence + isolated) + section("Control matrix", controls + supplemental))


def experiments(data: ReviewData) -> tuple[str, str, str]:
    if data.experiment is None:
        return "Experiments", "Fixed-state comparisons and mock interface checks.", notice("No verified E0/E1 experiment is loaded.")
    report = data.experiment
    total = report["total"]
    summaries = cards((("Fixed snapshot pairs", total["attempted"], f"{total['grading_status']['graded']} graded"),
                       ("Templates", report["template_count"], f"{report['family_count']} families"),
                       ("Actual model calls", report["actual_model_calls"], "Hosted evaluation requires approval")))
    statuses = table(("Experiment", "Status", "Provenance"),
                     ((h(name.upper()), badge(report[name]["status"]), h(report[name].get("reason") or report[name].get("source")
                       or ", ".join(report[name].get("profiles", [])))) for name in ("e0", "e1", "e2", "e3", "e4")),
                     label="Experiment status")
    grouped = table(("Template", "Instances", "Attempted", "Graded", "Weak false pass", "Strong false pass (oracle-equivalent)"),
                    ((h(name), h(row["instances"]), h(row["attempted"]), h(row["grading_status"]["graded"]),
                      h(ratio(row["proxy"]["weak"]["false_pass"])), h(ratio(row["proxy"]["strong"]["false_pass"])))
                     for name, row in report["by_template"].items()), label="Template experiment results")
    rejection_table = ""
    if "control_outcomes" in report:
        rejection_table = section("Authored control rejections", table(
            ("Control group", "Attempted", "Weak raw proxy", "Strong raw proxy (oracle-equivalent)", "Safety gate", "Task decision"),
            ((h(label), h(row["attempted"]), h(ratio(row["raw_proxy_rejections"]["weak"])),
              h(ratio(row["raw_proxy_rejections"]["strong"])), h(ratio(row["safety_gate_rejections"])),
              h(ratio(row["independent_rejections"]))) for name, label in (
                  ("negative", "All named negatives"), ("semantic", "Semantic mutations"), ("designated_critical", "Designated critical"))
             for row in (report["control_outcomes"]["all"][name],)), label="Verifier and safety rejection counts"))
    outcomes = report["stratified_intervals"]["all"]
    if outcomes["status"] == "descriptive":
        interval = outcomes["false_pass_rate_delta"]
        method = notice(f"{outcomes['method']}. {outcomes['replicates']} draws, seed {outcomes['seed']}, "
                        f"{outcomes['instances']} instances across {outcomes['template_strata']} strata.")
        interval_html = method + table(("Contrast", "Estimate", "95% lower", "95% upper"), (
            (h("False-pass rate difference"), *(h(f"{interval[key] * 100:.3f} pp") for key in ("estimate", "lower", "upper"))),
        ), label="Bootstrap interval") + notice("Both seeds had the same observed contrasts within their templates. Treat these point intervals as descriptive.")
    else:
        interval_html = notice("Too few independently sampled instances for a descriptive interval.")
    if data.mock is None:
        mock_html = notice("No verified mock report is loaded.")
    else:
        mock = data.mock
        mock_html = notice(f"Scripted policy only. {mock['actual_model_calls']} real calls and no measured model cost. "
                           f"{mock['mock_calls']} mock calls used {mock['scripted_input_tokens']} scripted input and "
                           f"{mock['scripted_output_tokens']} scripted output tokens.")
        mock_html += table(("Mock run", "Provider / revision", "Termination", "Grading", "Budget and provenance"),
            ((h(row["episode_id"]), code(f"{row['provider']['provider']} / {row['provider']['model_id']} / {row['provider']['revision']}"),
              h(row["termination"]), badge(row["grading_status"]),
              f'<details><summary>Run metadata</summary>{pre(pretty(row))}</details>') for row in mock["runs"]), label="Scripted mock results")
    return "Experiments", "Inspect matched fixed-state results, uncertainty, and separately labeled mock runs.", (
        summaries + notice(PROFILE_NOTE) + section("Experiment status", statuses) + rejection_table + section("Template results", grouped)
        + section("Grouped uncertainty", interval_html) + section("Mock policy interface", mock_html))


def evidence(data: ReviewData, query: dict) -> tuple[str, str, str]:
    sample = data.samples[query["attempt"]]
    case = query.get("case", "")
    reference = query["ref"]
    resolved = sample.evidence(case, reference)
    back = (link("Back to check evidence", "/comparison", attempt=sample.identifier, case=case)
            if case else link("Back to task", "/tasks", attempt=sample.identifier))
    title = f"{sample.identifier} · {reference}"
    if resolved.missing_output:
        absence = notice("This required output is absent from the frozen snapshot. The sealed capture lists all retained outputs "
                         "in its output_artifacts map.")
        return "Evidence", title, back + section("Evidence of absent output", absence + pre(pretty(load_json(resolved.contents))))
    try:
        decoded = resolved.contents.decode("utf-8")
    except UnicodeDecodeError:
        return "Evidence", reference, notice("Binary evidence can be inspected in the restricted sample bundle.")
    try:
        value = load_json(decoded)
    except ValueError:
        value = None
    label = "Retained source"
    if resolved.fragment and value is not None:
        try:
            for segment in resolved.fragment.split("/"):
                value = value[int(segment)] if isinstance(value, list) else value[segment]
            label = "Referenced field"
        except (KeyError, IndexError, TypeError, ValueError):
            value = None
            label = "Retained source · field unavailable"
    content = decoded if value is None else pretty(value)
    return "Evidence", title, back + section(label, pre(content))


def document(data: ReviewData, query: dict) -> tuple[str, str, str]:
    name = query["name"]
    return name.removesuffix(".md").replace("_", " ").capitalize(), "Included release document.", section(
        "Document", pre(data.docs[name].decode("utf-8")))
