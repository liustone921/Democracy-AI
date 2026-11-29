"""python -m affect.datasets: fetches every direct-download file missing under AFFECT_PUBLIC and checks every SHA-256.

A file already in place is never overwritten, only checked. A download or an archive member lands in `<file>.part`
and takes its name once its SHA-256 matches the catalogue's; a mismatch keeps the `.part` for inspection. A file no
download gives is listed with its set's manual steps. The exit code is 1 when a file is missing or differs.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.request
import zipfile
from enum import StrEnum
from pathlib import Path

from affect import paths
from affect.datasets import CATALOGUE, File

AGENT = "democracy-ai-datasets"  # saifmohammad.com answers urllib's default User-Agent with 406 Not Acceptable
CHUNK = 1 << 20


class Outcome(StrEnum):
    """What became of one file: in place and matching, fetched, differing, waiting for a hand, or failed."""

    PRESENT = "present"
    FETCHED = "fetched"
    DIFFERS = "differs"
    MANUAL = "manual"
    FAILED = "failed"


def sha256(path: Path) -> str:
    """The file's SHA-256, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, target: Path) -> None:
    """Writes the body `url` answers, redirects followed, to `target`."""
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out, CHUNK)


def _extract(archive: Path, member: str, target: Path) -> None:
    """Writes one member of a zip or tar archive to `target`; nothing else of the archive touches the disk."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as files, files.open(member) as source, target.open("wb") as out:
            shutil.copyfileobj(source, out, CHUNK)
        return
    with tarfile.open(archive) as files:
        source = files.extractfile(member)
        if source is None:
            raise KeyError(f"{member} is not a regular file of {archive.name}")
        with source, target.open("wb") as out:
            shutil.copyfileobj(source, out, CHUNK)


def obtain(folder: Path, file: File) -> tuple[Outcome, str]:
    """Checks `file` under `folder` if it is there, else downloads or extracts it; the outcome and a detail to print."""
    target = folder / file.path
    if target.exists():
        return (Outcome.PRESENT, "") if sha256(target) == file.sha256 else (Outcome.DIFFERS, ": not overwritten")
    if not file.url and not file.archive:
        return Outcome.MANUAL, ""
    part = target.with_name(f"{target.name}.part")
    part.parent.mkdir(parents=True, exist_ok=True)
    try:
        if file.url:
            _download(file.url, part)
        else:
            _extract(folder / str(file.archive), file.path, part)
    except (OSError, KeyError, zipfile.BadZipFile, tarfile.TarError) as error:
        return Outcome.FAILED, f": {error}"
    if sha256(part) != file.sha256:
        return Outcome.DIFFERS, f": the download is kept as {part.name}"
    part.rename(target)
    return Outcome.FETCHED, ""


def main() -> None:
    """Obtains every set's files, prints each one not already in place, then the manual steps of the sets that wait."""
    problems = 0
    for dataset in CATALOGUE:
        folder = paths.PUBLIC / dataset.folder
        waiting = False
        for file in dataset.files:
            outcome, detail = obtain(folder, file)
            if outcome != Outcome.PRESENT:
                print(f"[datasets] {outcome.value} {Path(dataset.folder, file.path).as_posix()}{detail}", flush=True)
            problems += outcome not in (Outcome.PRESENT, Outcome.FETCHED)
            waiting |= outcome == Outcome.MANUAL
        if waiting:
            print(f"[datasets] {dataset.name} by hand: {dataset.steps.format(folder=folder)}", flush=True)
    print(f"[datasets] {problems} files missing or differing under {paths.PUBLIC}", flush=True)
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
