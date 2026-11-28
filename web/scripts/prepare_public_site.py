"""Check and package the synthetic-only Pages release. Standard library only.

This gate limits accidental publication; it does not certify legal compliance.
The legacy EDA file and competition data are never read or copied by this script.
"""

from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil


WEB_ROOT = Path(__file__).resolve().parents[1]
ASSETS = (
    "index.html", "styles.css", "app.js", "data.js", "favicon.svg",
    "methods.md", "privacy.md", "LICENSE.txt",
)
ATTRIBUTION = (
    "The present code is developed during a contest called « HI!CKATHON » organized at the request of "
    "HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center"
)
PAPER_URL = "https://socialeconomicslab.org/wp-content/uploads/2025/07/emotions.pdf"
FORBIDDEN_JS = re.compile(
    r"\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|FileReader|localStorage|sessionStorage|indexedDB|eval)\s*(?:\(|\.|\b)"
    r"|\bsendBeacon\b|\bimport\s*\(|\bnew\s+Function\s*\("
)


class PublicationError(ValueError):
    """The source is outside this release's approved publication boundary."""


def normalised_sha256(path: Path) -> str:
    """Keep the review fingerprint stable across Windows CRLF and Git LF checkouts."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class PublicHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.csp = ""
        self.scripts: list[str] = []
        self.ids: set[str] = set()
        self.fragments: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag in {"form", "iframe", "object", "embed", "base", "img"}:
            raise PublicationError(f"HTML element requires a separate publication review: {tag}")
        if tag == "input" and a.get("type", "").lower() == "file":
            raise PublicationError("File-import controls are not allowed in this release.")
        if any(name.lower().startswith("on") for name in a):
            raise PublicationError("Inline event handlers are not allowed.")
        if "id" in a:
            if a["id"] in self.ids:
                raise PublicationError("Duplicate HTML id.")
            self.ids.add(a["id"])
        if tag == "script":
            if a.get("src") not in {"app.js", "data.js"}:
                raise PublicationError("Only the two reviewed local scripts may be loaded.")
            self.scripts.append(a["src"])
        if tag == "meta" and a.get("http-equiv", "").lower() == "content-security-policy":
            self.csp = a.get("content", "")
        for name in ("src", "href"):
            target = a.get(name)
            if target is None:
                continue
            if target.startswith("#"):
                self.fragments.append(target[1:])
            elif name == "href" and tag == "a" and target == PAPER_URL:
                continue
            elif target not in ASSETS:
                raise PublicationError("A resource or link points outside the approved release.")


def validate_public_source(web_root: Path = WEB_ROOT) -> tuple[Path, ...]:
    public = web_root / "dist"
    if public.is_symlink() or not public.is_dir():
        raise PublicationError("dist must be a normal directory.")
    if {p.name for p in public.iterdir()} != set(ASSETS):
        raise PublicationError("dist must contain exactly the eight approved web assets; remove unexpected exports from the public directory.")
    paths = tuple(public / name for name in ASSETS)
    if any(p.is_symlink() or not p.is_file() or p.resolve().parent != public.resolve() for p in paths):
        raise PublicationError("Every public asset must be a regular local file.")
    texts = {p.name: p.read_text(encoding="utf-8") for p in paths}
    policy = json.loads((web_root / "publication.json").read_text(encoding="utf-8"))
    if policy.get("mode") != "synthetic-only":
        raise PublicationError("This release must remain synthetic-only.")
    digest = policy.get("demo_data_sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or normalised_sha256(public / "data.js") != digest:
        raise PublicationError("The synthetic generator differs from the reviewed fingerprint. Review publication permissions before replacing data.")
    if "synthetic: true" not in texts["data.js"] or "'BC_DEMO_DATA'" not in texts["data.js"]:
        raise PublicationError("The reviewed synthetic-data marker is missing.")
    for name in ("app.js", "data.js"):
        if FORBIDDEN_JS.search(texts[name]):
            raise PublicationError(f"Application networking, file reading or persistence is not permitted: {name}")
    page = PublicHTML()
    page.feed(texts["index.html"])
    page.close()
    if page.scripts != ["data.js", "app.js"]:
        raise PublicationError("Load the reviewed data generator before the application, exactly once.")
    for directive in ("connect-src 'none'", "object-src 'none'", "base-uri 'none'", "form-action 'none'"):
        if directive not in page.csp:
            raise PublicationError("The restrictive content policy is missing a required directive.")
    if any(fragment not in page.ids for fragment in page.fragments):
        raise PublicationError("A navigation link has no matching section.")
    if ATTRIBUTION not in texts["index.html"] or "MIT License" not in texts["LICENSE.txt"]:
        raise PublicationError("The required project attribution or software licence is missing.")
    if not {"experimental", "educational"}.issubset(set(re.findall(r"[a-z]+", texts["index.html"].lower()))):
        raise PublicationError("The experimental and educational purpose must be visible.")
    return paths


def prepare(output: Path, web_root: Path = WEB_ROOT) -> tuple[str, ...]:
    paths = validate_public_source(web_root)
    destination = output.resolve()
    repo = web_root.resolve().parent
    if destination == repo or repo in destination.parents or destination in repo.parents:
        raise PublicationError("Choose a fresh artifact directory outside the repository.")
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise PublicationError("The artifact directory must be new or empty; existing contents are never deleted.")
    destination.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copyfile(path, destination / path.name)
    return tuple(p.name for p in paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        assets = tuple(p.name for p in validate_public_source()) if args.check else prepare(args.output)
    except (PublicationError, OSError, UnicodeError, json.JSONDecodeError) as error:
        parser.exit(1, f"Publication blocked: {error}\n")
    print(json.dumps({"mode": "synthetic-only", "assets": assets, "files": len(assets)}))


if __name__ == "__main__":
    main()
