"""Keep local documentation navigable from the repo and the docs index."""

import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def local_links(page: Path) -> list[tuple[Path, str]]:
    prose = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.M | re.S)
    links = []
    for href in re.findall(r"\]\(([^)\s]+)\)", prose):
        if ":" in href or href.startswith("//"):
            continue
        name, _, anchor = unquote(href).partition("#")
        target = (page.parent / name).resolve() if name else page
        assert target.is_relative_to(ROOT) and target.exists(), f"{page.name} links to {href}"
        links.append((target, anchor))
    return links


def test_documentation_links() -> None:
    for page in [*DOCS.rglob("*.md"), *ROOT.glob("*.md")]:
        for target, anchor in local_links(page):
            if not anchor or target.suffix != ".md":
                continue
            headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
            slugs = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings}
            assert anchor in slugs, f"{page.name} links to missing {target.name}#{anchor}"


def test_every_document_has_a_path_from_the_index() -> None:
    pages = set(DOCS.rglob("*.md"))
    todo = [DOCS / "README.md"]
    while todo:
        page = todo.pop()
        if page in pages:
            pages.remove(page)
            todo.extend(target for target, _ in local_links(page) if target in pages)
    assert not pages, sorted(str(page.relative_to(ROOT)) for page in pages)
