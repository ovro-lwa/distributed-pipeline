"""Code version of a deployment: the git commit it was made from.

`git archive` fills COMMIT (export-subst, see .gitattributes); in a git checkout the commit is asked
from git, with "-dirty" if the package has uncommitted changes."""
from __future__ import annotations

import os
import subprocess

COMMIT = "$Format:%H$"


def commit() -> str:
    """The commit hash of this code ("<hash>-dirty" for a modified checkout, "unknown" without git)."""
    if not COMMIT.startswith("$"):
        return COMMIT
    here = os.path.dirname(os.path.abspath(__file__))
    pkg = os.path.dirname(os.path.dirname(here))
    try:
        head = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", pkg], capture_output=True,
                               text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")
