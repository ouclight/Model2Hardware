"""Repeat all offline D03–D09 browser tests on both D09 reports, including engineering mode."""

import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODES = ("fused", "materialized")
ENGINES = ("chromium", "firefox")
SUITES = (
    "interaction",
    "smoke",
    "learning",
    "layers",
    "nodes",
    "modules",
    "data",
    "playback",
    "history",
)


def run(root: Path, out: Path, layers: Path):
    if not __debug__:
        raise RuntimeError("browser tests require assertions")
    out.mkdir(parents=True, exist_ok=False)

    def check(job):
        suite, mode, browser = job
        name = f"{suite}-{mode}-{browser}"
        script = Path(__file__).with_name(f"browser_{suite}.py")
        folder = root / mode
        if suite in ("smoke", "interaction"):
            args = [folder, "--browser", browser, "--result-json", out / (name + ".json")]
        else:
            args = [folder / "report.html", browser]
            if suite == "layers":
                args.append(layers)
            args.append(out / name)
        with (out / (name + ".log")).open("xb") as log:
            result = subprocess.run(
                [sys.executable, script, *args], stdout=log, stderr=subprocess.STDOUT, timeout=900
            )
        print(name, result.returncode, flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=8) as pool:
        failures = list(pool.map(check, itertools.product(SUITES, MODES, ENGINES)))
    if any(failures):
        raise RuntimeError(f"{sum(bool(f) for f in failures)} browser jobs failed; inspect logs")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
