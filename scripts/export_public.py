"""Export the current source tree without Git history or ignored local files.

Run from any directory: python scripts/export_public.py [destination]
The destination must not exist. Default: runs/public-release.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent.parent


def export(destination: Path) -> int:
    destination = destination.resolve()
    if destination.exists():
        raise ValueError(f"Destination already exists: {destination}")
    if destination == ROOT or ROOT.is_relative_to(destination):
        raise ValueError("Destination must not contain the source repository")

    result = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    )
    candidates = set(result.split(b"\0")) - {b""}
    # Also exclude ignored files that may have been tracked in an earlier commit.
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=ROOT,
        input=b"\0".join(sorted(candidates)) + b"\0", capture_output=True, check=False,
    )
    if ignored.returncode not in (0, 1):
        raise RuntimeError(ignored.stderr.decode(errors="replace"))
    candidates -= set(ignored.stdout.split(b"\0"))
    sources = []
    for name in sorted(candidates):
        relative = Path(name.decode("utf-8"))
        source = ROOT / relative
        if source.is_symlink():
            raise ValueError(f"Review symlink before exporting: {relative}")
        if not source.resolve().is_relative_to(ROOT) or ".git" in relative.parts:
            raise ValueError(f"Unexpected source path: {relative}")
        if source.is_file():
            sources.append((source, relative))

    destination.mkdir(parents=True)
    for source, relative in sources:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return len(sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, default=ROOT / "runs" / "public-release")
    args = parser.parse_args()
    count = export(args.destination)
    print(f"Exported {count} files to {args.destination.resolve()} (no Git history).")
