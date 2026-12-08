from __future__ import annotations

import ast
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = REPO_ROOT / "raddest"
DOC_URL_RE = re.compile(r"https://github\.com/astro-jingtao/raddest/blob/main/([^\s)`]+)")
HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")


def _github_slug(heading: str) -> str:
    slug = heading.strip().lower()
    slug = re.sub(r"[^\w\s-]", "", slug)
    return slug.replace(" ", "-")


def _markdown_anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = HEADING_RE.match(line)
        if not match:
            continue
        base = _github_slug(match.group(1))
        count = counts.get(base, 0)
        counts[base] = count + 1
        anchors.add(base if count == 0 else f"{base}-{count}")
    return anchors


def _docstring_doc_urls() -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for py_file in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            doc = ast.get_docstring(node, clean=False)
            if not doc:
                continue
            found.extend(
                (py_file.relative_to(REPO_ROOT), match.group(1).rstrip(".,;:"))
                for match in DOC_URL_RE.finditer(doc)
            )
    return found


class TestDocstringLinks:
    def test_github_doc_urls_match_local_files_and_anchors(self):
        urls = _docstring_doc_urls()
        assert urls, "expected at least one GitHub doc URL in raddest/ docstrings"

        anchor_cache: dict[Path, set[str]] = {}
        missing: list[str] = []
        for source, target in urls:
            rel_path, _, anchor = target.partition("#")
            file_path = REPO_ROOT / rel_path
            if not file_path.is_file():
                missing.append(f"{source}: missing file {rel_path}")
                continue
            if anchor:
                anchors = anchor_cache.setdefault(file_path, _markdown_anchors(file_path))
                if anchor not in anchors:
                    missing.append(f"{source}: missing anchor #{anchor} in {rel_path}")

        assert not missing, "\n".join(missing)
