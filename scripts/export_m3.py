"""M3 A developer entry: export an existing Artifact, without changing product CLI."""

import argparse
import hashlib
import sys
from pathlib import Path
from typing import NoReturn

from pydantic import ValidationError

from model2hardware.cli import MAX_INPUT_BYTES, json_text, load_artifact
from model2hardware.report_bundle import build_bundle, write_bundle


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, json_text({"error": "invalid_arguments"}))


def input_hash(path: Path) -> str:
    if not path.is_file():
        raise OSError("input must be a regular file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("input exceeds the configured byte limit")
    return hashlib.sha256(raw).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = Parser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        # Hash both sides of loading so an input changed during reading is rejected.
        before = input_hash(args.input)
        artifact = load_artifact(args.input)
        after = input_hash(args.input)
        if before != after:
            raise ValueError("input changed during export")
        write_bundle(args.output_dir, build_bundle(artifact, input_sha256=before))
    except ValidationError:
        print(json_text({"error": "invalid_contract"}), file=sys.stderr, end="")
        return 2
    except (ValueError, RecursionError):
        print(json_text({"error": "invalid_input"}), file=sys.stderr, end="")
        return 2
    except OSError:
        print(json_text({"error": "io_error"}), file=sys.stderr, end="")
        return 3
    print(
        json_text(
            {
                "status": "exported",
                "scope": "m3a_developer_preview",
                "semantic_coverage": artifact.semantic_coverage,
                "browser_verification": "not_recorded",
                "visual_acceptance": "requires_human_review",
            }
        ),
        end="",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
