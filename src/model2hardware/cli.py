"""Offline draft-contract tools and explicitly partial M2 model graph construction."""

import argparse
import json
import sys
from pathlib import Path
from typing import NoReturn

from pydantic import ValidationError

from model2hardware import __version__
from model2hardware.contracts import Artifact
from model2hardware.devices import empty_catalog, recommend
from model2hardware.exports import nodes_csv
from model2hardware.kimi3 import _build_kimi3_decode
from model2hardware.runtime_profile import load_runtime_baseline
from model2hardware.scenarios import DEFAULT_HISTORY_TOKENS, _make_kimi3_decode_scenario
from model2hardware.snapshots import DEFAULT_MANIFEST

# M2 C per-node metrics make the full artifact approximately 160 MiB.
# Keep a finite bound; do not truncate the graph or change the JSON contract.
MAX_INPUT_BYTES = 256 * 1024 * 1024


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, json_text({"error": "invalid_arguments"}))


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError("non-finite JSON numbers are not supported")


def load_artifact(path: Path) -> Artifact:
    with path.open("rb") as stream:
        data = stream.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("draft CLI input exceeds the configured byte limit")
    payload: object = json.loads(
        data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant
    )
    return Artifact.model_validate(payload)


def json_text(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def write_output(path: Path, content: str) -> None:
    """Create new output or accept identical bytes; never replace different content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(content.encode("utf-8"))
    except FileExistsError:
        if path.is_symlink() or not path.is_file():
            raise OSError("output already exists and is not a regular file") from None
        if path.stat().st_size != len(content.encode("utf-8")):
            raise OSError("refusing to replace different output content") from None
        if path.read_bytes() != content.encode("utf-8"):
            raise OSError("refusing to replace different output content") from None


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description="Draft contracts and partial KIMI 3 Decode analysis")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser(
        "validate", help="check artifact structure, not model correctness"
    )
    validate.add_argument("input", type=Path)
    validate.add_argument(
        "--output", type=Path, help="write deterministic normalized artifact JSON"
    )
    schema = commands.add_parser("schema", help="export draft field schema (not all graph rules)")
    schema.add_argument("--output", type=Path)
    catalog = commands.add_parser("catalog", help="show the empty catalog and unavailable advice")
    catalog.add_argument("--output", type=Path)
    scenario = commands.add_parser("scenario", help="build the accepted KIMI 3 scenario, not an IR")
    scenario.add_argument("--target-tokens-per-second", type=float, required=True)
    scenario.add_argument("--history-tokens", type=int, default=DEFAULT_HISTORY_TOKENS)
    scenario.add_argument("--sources-root", type=Path, default=Path("sources"))
    scenario.add_argument("--output", type=Path)
    scenario.add_argument(
        "--runtime-profile", type=Path, help="explicit approved KIMI 3 runtime profile"
    )
    build = commands.add_parser("build-kimi3", help="build the partial M2 KIMI Decode artifact")
    build.add_argument("--target-tokens-per-second", type=float, required=True)
    build.add_argument("--history-tokens", type=int, default=DEFAULT_HISTORY_TOKENS)
    build.add_argument("--sources-root", type=Path, default=Path("sources"))
    build.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    build.add_argument("--output", type=Path)
    build.add_argument("--nodes-csv", type=Path)
    build.add_argument(
        "--runtime-profile", type=Path, help="explicit approved KIMI 3 runtime profile"
    )
    args = parser.parse_args(argv)
    try:
        profile = (
            load_runtime_baseline(args.runtime_profile)
            if args.command in {"scenario", "build-kimi3"} and args.runtime_profile is not None
            else None
        )
        if args.command == "build-kimi3":
            if (
                args.output is not None
                and args.nodes_csv is not None
                and args.output.resolve() == args.nodes_csv.resolve()
            ):
                raise ValueError("JSON and CSV need different output paths")
            selected = _make_kimi3_decode_scenario(
                sources_root=args.sources_root,
                target_tokens_per_second=args.target_tokens_per_second,
                history_tokens=args.history_tokens,
                runtime_profile=profile,
            )
            artifact = _build_kimi3_decode(
                selected,
                sources_root=args.sources_root,
                manifest_path=args.manifest,
                runtime_profile=profile,
            )
            content = json_text(artifact.model_dump(mode="json"))
            if len(content.encode("utf-8")) > MAX_INPUT_BYTES:
                raise ValueError("generated artifact exceeds the configured byte limit")
            if args.output is None:
                print(content, end="")
            else:
                write_output(args.output, content)
            if args.nodes_csv is not None:
                write_output(args.nodes_csv, nodes_csv(artifact))
            if args.output is not None:
                print(
                    json_text(
                        {
                            "status": "partial",
                            "semantic_coverage": artifact.semantic_coverage,
                            "nodes": len(artifact.ir.nodes),
                            "unsupported_operators": sum(
                                node.support == "unsupported" for node in artifact.ir.nodes
                            ),
                        }
                    ),
                    end="",
                )
        elif args.command == "validate":
            artifact = load_artifact(args.input)
            if args.output is not None:
                write_output(args.output, json_text(artifact.model_dump(mode="json")))
            print(
                json_text(
                    {
                        "status": "valid",
                        "scope": "structure_only",
                        "contract_status": "draft",
                        "purpose": artifact.purpose,
                        "semantic_coverage": artifact.semantic_coverage,
                        "unsupported_node_ids": [
                            node.id for node in artifact.ir.nodes if node.support == "unsupported"
                        ],
                    }
                ),
                end="",
            )
        else:
            if args.command == "schema":
                payload = Artifact.model_json_schema()
            elif args.command == "scenario":
                selected = _make_kimi3_decode_scenario(
                    sources_root=args.sources_root,
                    target_tokens_per_second=args.target_tokens_per_second,
                    history_tokens=args.history_tokens,
                    runtime_profile=profile,
                )
                payload = selected.model_dump(mode="json")
            else:
                directory = empty_catalog()
                payload = {
                    "catalog": directory.model_dump(mode="json"),
                    "recommendation": recommend(directory).model_dump(mode="json"),
                }
            content = json_text(payload)
            if args.output is None:
                print(content, end="")
            else:
                write_output(args.output, content)
        return 0
    except ValidationError as error:
        print(
            json_text(
                {
                    "error": "invalid_contract",
                    "issues": [
                        {
                            "location": list(item["loc"]),
                            "type": item["type"],
                            "message": item["msg"],
                        }
                        for item in error.errors(include_url=False, include_input=False)
                    ],
                }
            ),
            file=sys.stderr,
            end="",
        )
        return 2
    except (ValueError, RecursionError):
        print(json_text({"error": "invalid_input"}), file=sys.stderr, end="")
        return 2
    except OSError:
        print(json_text({"error": "io_error"}), file=sys.stderr, end="")
        return 3
