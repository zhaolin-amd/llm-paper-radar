"""Check paper interpretation landing pages against the paper-interpret template."""

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

TEMPLATE = Path(__file__).resolve().parents[1] / "skills/paper-interpret/README.template.md"
HEADING = re.compile(r"^## (.+?)\s*$", re.MULTILINE)
LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def navigation_rows(markdown: str) -> list[list[str]]:
    """Read the first pipe table in the navigation section."""
    section = re.search(r"^## 解读导航\s*\n(.*?)(?=^## |\Z)", markdown, re.MULTILINE | re.DOTALL)
    if not section:
        return []
    rows = []
    for line in section[1].splitlines():
        line = line.strip()
        if line.startswith("|"):
            rows.append([cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip("|"))])
        elif rows:
            break
    return rows


def check(path: Path, template: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    # Headings inside fenced examples belong to the example, not the hub.
    text = re.sub(
        r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$", "", text, flags=re.MULTILINE | re.DOTALL
    )
    errors = []
    if not re.match(r"\A# [^\n]+ — [^\n]+\n\s*\n>\s+\S", text):
        errors.append("use a '# 简称 — 公开标识' title followed by a quoted takeaway")
    if any(token in text for token in re.findall(r"\{\{[^{}\n]+\}\}", template)):
        errors.append("replace the template placeholders with paper-specific content")
    headings = HEADING.findall(template)
    if HEADING.findall(text) != headings:
        errors.append("expected these sections in order: " + " → ".join(headings))

    rows = navigation_rows(text)
    expected = navigation_rows(template.replace("{{目录名}}", path.parent.name))
    if not rows or rows[0] != expected[0]:
        errors.append("use the 解读导航 table with columns 角度 | 文件 | 内容")
        return errors
    if len(rows) < 2 or len(rows[1]) != 3 or not all(re.fullmatch(r":?-+:?", c) for c in rows[1]):
        errors.append("add the three-column Markdown table separator")
    if [row[0] for row in rows[2:]] != [row[0] for row in expected[2:]]:
        errors.append("expected navigation rows: " + " → ".join(row[0] for row in expected[2:]))
        return errors
    for row, spec in zip(rows[2:], expected[2:], strict=True):
        if len(row) != 3 or not all(row):
            errors.append(
                f"{row[0]}: fill all three cells, including the actual coverage or status"
            )
            continue
        targets = [path.parent / unquote(url.split("#")[0]) for url in LINK.findall(row[1])]
        for target in targets:
            if not target.is_file():
                errors.append(f"{row[0]}: file does not exist: {target}")
        linked_files = {p.resolve() for p in targets}
        for name in LINK.findall(spec[1]):
            target = path.parent / name
            if target.is_file() and target.resolve() not in linked_files:
                errors.append(f"{row[0]}: add a link to {name}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readmes", type=Path, nargs="+", metavar="README.md")
    paths = parser.parse_args().readmes
    template = TEMPLATE.read_text(encoding="utf-8")
    ok = True
    for path in paths:
        try:
            errors = check(path, template)
        except OSError as exc:
            errors = [str(exc)]
        for message in errors:
            print(f"{path}: {message}", file=sys.stderr)
        if errors:
            ok = False
    if ok:
        print(f"Validated {len(paths)} interpretation README(s).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
