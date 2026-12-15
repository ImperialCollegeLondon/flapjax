"""
Fail if either wheel's contents differ from the git-tracked source tree.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE = "src/flapjax"

# Mirrors [tool.hatch.build.targets.wheel] exclude in pyproject.toml
WHEEL_EXCLUDE = ["src/flapjax/tests", "**/*.ipynb"]


def tracked_files() -> set[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", SOURCE],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
        text=True,
    )
    return {path.removeprefix("src/") for path in result.stdout.split("\0") if path}


def wheel_members(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as archive:
        return {name for name in archive.namelist() if name.startswith("flapjax/")}


def find_wheel(dist_dir: Path, prefix: str) -> Path:
    wheels = sorted(dist_dir.glob(f"{prefix}-*.whl"))
    if len(wheels) != 1:
        found = ", ".join(wheel.name for wheel in wheels) or "none"
        message = f"expected exactly one {prefix} wheel in {dist_dir}, found: {found}"
        raise SystemExit(f"ERROR: {message}")
    return wheels[0]


def check_exclude_config() -> list[str]:
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        exclude = tomllib.load(f)["tool"]["hatch"]["build"]["targets"]["wheel"]["exclude"]
    if exclude != WHEEL_EXCLUDE:
        return [
            "flapjax wheel exclude patterns changed; update WHEEL_EXCLUDE in this script",
            f"  pyproject.toml: {exclude}",
            f"  this script:    {WHEEL_EXCLUDE}",
        ]
    return []


def compare(name: str, expected: set[str], actual: set[str]) -> list[str]:
    errors = []
    for label, paths in (("missing from", expected - actual), ("unexpected in", actual - expected)):
        if paths:
            shown = sorted(paths)
            errors.append(f"{len(paths)} files {label} {name}:")
            errors.extend(f"  {path}" for path in shown[:10])
            if len(shown) > 10:
                errors.append(f"  ... and {len(shown) - 10} more")
    return errors


def main() -> int:
    dist_dir = REPO_ROOT / (sys.argv[1] if len(sys.argv) > 1 else "dist")
    tracked = tracked_files()
    if not tracked:
        print(f"ERROR: no tracked files under {SOURCE}", file=sys.stderr)
        return 1

    expected_minimal = {
        path
        for path in tracked
        if not path.startswith("flapjax/tests/") and not path.endswith(".ipynb")
    }

    errors = check_exclude_config()
    errors += compare(
        "the flapjax wheel", expected_minimal, wheel_members(find_wheel(dist_dir, "flapjax"))
    )
    errors += compare(
        "the flapjax-full wheel", tracked, wheel_members(find_wheel(dist_dir, "flapjax_full"))
    )

    if errors:
        print("ERROR: wheel contents do not match the tracked source tree:", file=sys.stderr)
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    print(f"OK: flapjax ships {len(expected_minimal)} files, flapjax-full ships {len(tracked)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
