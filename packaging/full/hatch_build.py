"""Ship exactly the git-tracked contents of ``src/flapjax`` in the flapjax-full wheel."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

SOURCE = "src/flapjax"


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        repo_root = Path(self.root).parents[1]
        try:
            tracked = subprocess.run(
                ["git", "ls-files", "-z", SOURCE],
                cwd=repo_root,
                capture_output=True,
                check=True,
                text=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            msg = f"flapjax-full must be built from a git checkout of the repository: {exc}"
            raise RuntimeError(msg) from exc

        paths = [path for path in tracked.split("\0") if path]
        if not paths:
            msg = f"No tracked files under {SOURCE}"
            raise RuntimeError(msg)

        build_data["force_include"] = {
            str(repo_root / path): path.removeprefix("src/") for path in paths
        }
