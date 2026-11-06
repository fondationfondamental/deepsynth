"""Compare two experiment folders file by file.

    python tests/reproducibility/compare_experiments.py experiments/<reference> experiments/<new>

Used to prove that a change in the code did not change the results: run the same
config on the same machine, then compare the new experiment folder with the
reference. The pipeline is deterministic on one machine, so every file must be
byte-identical, except for what is not a result:

  - logs/ and .DS_Store are skipped;
  - the comment header of config.yaml (date, command, git commit) is skipped;
  - in text files, the name of the experiment folder is removed before comparing,
    because several files record paths inside their own folder.

Exit code: 0 if every file is the same, 1 otherwise, 2 if a folder does not exist.

This file imports nothing from the repository, so refactoring the code never changes it.
"""

import argparse
import sys
from pathlib import Path

SKIPPED_DIRS = {"logs"}                 # one log per step: timings and progress bars, not results
SKIPPED_NAMES = {".DS_Store"}           # written by macOS Finder
TEXT_SUFFIXES = {".csv", ".json", ".html", ".txt", ".yaml", ".yml"}
FOLDER_PLACEHOLDER = b"<EXPERIMENT>"    # replaces the folder name inside text files

SAME, DIFF, MISSING, EXTRA = "SAME", "DIFF", "MISSING", "EXTRA"


def list_files(root: Path) -> set[str]:
    """List the files of an experiment folder that hold results.

    Args:
        root (Path): Experiment folder.

    Returns:
        set[str]: Paths relative to root, with '/' separators, without the skipped files.
    """
    files = set()
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if path.is_file() and rel.parts[0] not in SKIPPED_DIRS and path.name not in SKIPPED_NAMES:
            files.add(rel.as_posix())
    return files


def normalised_content(root: Path, rel: str) -> bytes:
    """Read a file in the form used for the comparison.

    Args:
        root (Path): Experiment folder the file belongs to.
        rel (str): Path of the file relative to root.

    Returns:
        bytes: The file content; for text files, with the folder name replaced by a
            placeholder; for the top-level config.yaml, without its comment lines.
    """
    data = (root / rel).read_bytes()
    if rel == "config.yaml":
        # the header records the date, the command and the git commit of the run
        data = b"".join(line for line in data.splitlines(keepends=True) if not line.startswith(b"#"))
    if Path(rel).suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(root.name.encode(), FOLDER_PLACEHOLDER)
    return data


def compare(reference: Path, new: Path) -> list[tuple[str, str]]:
    """Compare every result file of two experiment folders.

    Args:
        reference (Path): Experiment folder taken as the reference.
        new (Path): Experiment folder to check against it.

    Returns:
        list[tuple[str, str]]: (status, relative path) for every file, sorted by path.
            Status is SAME, DIFF, MISSING (only in the reference) or EXTRA (only in new).
    """
    ref_files, new_files = list_files(reference), list_files(new)
    results = []
    for rel in sorted(ref_files | new_files):
        if rel not in new_files:
            status = MISSING
        elif rel not in ref_files:
            status = EXTRA
        elif normalised_content(reference, rel) == normalised_content(new, rel):
            status = SAME
        else:
            status = DIFF
        results.append((status, rel))
    return results


def main(argv: list[str] | None = None) -> int:
    """Compare two experiment folders and print the files that are not the same.

    Args:
        argv (list[str] | None): Command-line arguments (default: sys.argv[1:]).

    Returns:
        int: 0 if every file is the same, 1 if some differ, 2 if a folder does not exist.
    """
    parser = argparse.ArgumentParser(description="Compare two experiment folders file by file.")
    parser.add_argument("reference", type=Path, help="experiment folder taken as the reference")
    parser.add_argument("new", type=Path, help="experiment folder to check against it")
    args = parser.parse_args(argv)

    for folder in (args.reference, args.new):
        if not folder.is_dir():
            print(f"ERROR: folder not found: {folder}", file=sys.stderr)
            return 2

    results = compare(args.reference, args.new)
    problems = [(status, rel) for status, rel in results if status != SAME]
    for status, rel in problems:
        print(f"{status:<8} {rel}")
    print(f"{len(results)} files compared: {len(results) - len(problems)} same, {len(problems)} not the same.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
