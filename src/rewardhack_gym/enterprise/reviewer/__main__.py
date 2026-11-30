from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import read_sources
from .release import assemble, export_public, open_release, verify_public
from .server import ReviewerServer


def main() -> int:
    parser = argparse.ArgumentParser(description="Build, verify, and inspect the local enterprise reviewer release.")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--docs", type=Path, default=Path("docs/enterprise"))
    build.add_argument("--license", type=Path, default=Path("LICENSE"))
    build.add_argument("--version", type=int, choices=(1, 2), default=1)
    raw = commands.add_parser("serve-pack", help="Inspect a trusted dataset ledger, including an incomplete or blocked pack")
    raw.add_argument("--port", type=int, default=8765)
    for command in (build, raw):
        for name in ("pack", "experiment", "mock"):
            required = name == "pack" or (name == "experiment" and command is build)
            command.add_argument(f"--{name}", type=Path, required=required)
            command.add_argument(f"--{name}-sha256", required=required)
    for name in ("serve", "verify", "export-public", "verify-public"):
        command = commands.add_parser(name)
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--manifest-sha256", required=True)
        if name == "serve":
            command.add_argument("--port", type=int, default=8765)
        if name == "export-public":
            command.add_argument("--out", type=Path, required=True)
        if name == "verify-public":
            command.add_argument("--public", type=Path, required=True)
            command.add_argument("--public-sha256", required=True)
    args = parser.parse_args()

    try:
        if args.command == "build":
            result = {"manifest_sha256": assemble(args.out, args.docs, args.pack, args.pack_sha256, args.experiment,
                                                args.experiment_sha256, args.mock, args.mock_sha256, license_file=args.license,
                                                version=args.version)}
        elif args.command == "export-public":
            result = {"manifest_sha256": export_public(args.bundle, args.manifest_sha256, args.out)}
        elif args.command == "verify-public":
            result = {"agent_files": verify_public(args.bundle, args.manifest_sha256, args.public, args.public_sha256)}
        else:
            if args.command == "serve-pack":
                data, _ = read_sources(args.pack, args.pack_sha256, args.experiment, args.experiment_sha256, args.mock, args.mock_sha256)
            else:
                data = open_release(args.bundle, args.manifest_sha256)
            if args.command.startswith("serve"):
                if not 0 <= args.port <= 65535:
                    raise ValueError("Port is outside the allowed range")
                with ReviewerServer(data, args.port) as server:
                    print(server.access_url, flush=True)
                    server.serve_forever()
                return 0
            result = {"qa": data.qa["summary"], "paired_cases": data.experiment["total"]["attempted"],
                      "mock_cases": data.mock["attempted"] if data.mock else 0}
    except KeyboardInterrupt:
        return 0
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.exit(1, f"Reviewer command failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
