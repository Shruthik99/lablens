"""Committed config files must never hardcode a user-specific absolute path (e.g.
C:\\Users\\<name>) -- the repo should work for anyone who clones it, with only a gitignored
local override (.dvc/config.local, airflow/.env) carrying a real machine-specific path.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

COMMITTED_CONFIG_FILES = (
    REPO_ROOT / ".dvc" / "config",
    REPO_ROOT / "airflow" / "docker-compose.yml",
    REPO_ROOT / "airflow" / ".env.example",
)

# Matches the shapes a machine-specific absolute path has actually taken in this repo's
# history: a Windows user profile path (C:\Users\<name> or C:/Users/<name>), the same path
# as seen from WSL (/mnt/c/Users/<name>), and POSIX home directories (/home/<name>,
# /Users/<name> on macOS).
USER_PATH_RE = re.compile(
    r"[A-Za-z]:[\\/][Uu]sers[\\/]\w+" r"|/mnt/[a-z]/[Uu]sers/\w+" r"|/home/\w+" r"|/Users/\w+"
)


def test_committed_config_files_have_no_user_specific_absolute_paths():
    offending = []
    for path in COMMITTED_CONFIG_FILES:
        text = path.read_text(encoding="utf-8")
        if USER_PATH_RE.search(text):
            offending.append(str(path.relative_to(REPO_ROOT)))
    assert not offending, f"user-specific absolute paths found in: {offending}"
