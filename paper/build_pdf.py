"""Render a paper Markdown draft to HTML + PDF (no LaTeX / pandoc needed).

Citations `[@key; @key2]` -> (Author, Year; ...), `@key` -> Author (Year), resolved from
paper/references.bib; an unknown key stops the build (citations are never invented).
The reference list contains the cited entries only. PDF via headless Google Chrome.

Usage:
    python paper/build_pdf.py paper/methods_draft.md [paper/CP4_H7_methods.pdf]
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import markdown

ACCENTS = {r"\~n": "ñ", r"\'i": "í", r"\'e": "é", r"\'E": "É", r"\"o": "ö", r"\"u": "ü", r"\"e": "ë",
           r"\'a": "á", r"\`e": "è", r"\&": "&"}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
body { font-family: 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.35; max-width: 17cm; margin: auto; }
h1 { font-size: 14pt; margin-top: 0.6em; } h2 { font-size: 11.5pt; margin: 0.9em 0 0.3em; }
p, li { text-align: justify; margin: 0.35em 0; } ul { padding-left: 1.2em; }
.title { font-size: 15pt; font-weight: bold; text-align: center; margin-bottom: 0.1em; }
.subtitle { text-align: center; font-style: italic; margin-bottom: 1em; }
.eq { text-align: center; margin: 0.6em 0; } .refs p { text-indent: -1.5em; padding-left: 1.5em; text-align: left; }
code { font-size: 9.5pt; }
@page { size: A4; margin: 2cm; }
"""


def clean(s: str) -> str:
    for k, v in ACCENTS.items():
        s = s.replace("{" + k + "}", v).replace(k, v)
    return re.sub(r"[{}]", "", s).replace("--", "–").strip()


def parse_bib(path: Path) -> dict[str, dict]:
    text = "\n".join(ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("%"))
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        fields = {k.lower(): clean(v) for k, v in re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*\n", m.group(3) + "\n", re.S)}
        fields["type"] = m.group(1).lower()
        out[m.group(2).strip()] = fields
    return out


def people(e: dict) -> tuple[list[str], bool]:
    raw = e.get("author") or e.get("editor", "")
    return [a.strip() for a in raw.split(" and ") if a.strip()], "author" not in e


def cite_name(e: dict) -> str:
    names, _ = people(e)
    last = [n.split(",")[0].strip() for n in names]
    if any(n.lower() == "others" for n in last) or len(last) > 2:
        return f"{last[0]} et al."
    return " and ".join(last)


def ref_entry(e: dict) -> str:
    names, editors = people(e)
    fmt = []
    for n in names:
        if n.lower() == "others":
            fmt.append("et al.")
            continue
        last, _, first = n.partition(",")
        initials = " ".join(f"{p[0]}." for p in re.split(r"[\s.]+", first.strip()) if p)
        fmt.append(f"{last.strip()}, {initials}".strip(", "))
    who = ", ".join(fmt) + (" (Eds.)" if editors else "")
    s = f"{who} ({e.get('year', 'n.d.')}). {e.get('title', '')}."
    if e.get("journal"):
        s += f" <i>{e['journal']}</i>"
        if e.get("volume"):
            s += f", {e['volume']}" + (f"({e['number']})" if e.get("number") else "")
        if e.get("pages"):
            s += f", {e['pages']}"
        s += "."
    elif e.get("publisher"):
        s += (f" {e['edition']} ed." if e.get("edition") else "") + f" {e['publisher']}" + \
             (f", {e['address']}" if e.get("address") else "") + "."
    elif e.get("howpublished"):
        s += f" {e['howpublished']}."
    if e.get("doi"):
        s += f" https://doi.org/{e['doi']}"
    return s


def resolve(md: str, bib: dict) -> tuple[str, list[str]]:
    cited: list[str] = []

    def use(k):
        if k not in bib:
            raise SystemExit(f"citation @{k} is not in references.bib - not inventing it")
        if k not in cited:
            cited.append(k)
        return bib[k]

    def group(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        return "(" + "; ".join(f"{cite_name(use(k))}, {bib[k]['year']}" for k in keys) + ")"

    md = re.sub(r"\[(@[^\]]+)\]", group, md)
    md = re.sub(r"(?<![\w/])@([A-Za-z][\w-]*\d{4}[\w-]*)", lambda m: f"{cite_name(use(m.group(1)))} ({bib[m.group(1)]['year']})", md)
    return md, cited


def disambiguate(bib: dict) -> None:
    """Same first-author label and year -> 2021a, 2021b (in key order of the .bib file)."""
    groups: dict[tuple, list[str]] = {}
    for k, e in bib.items():
        groups.setdefault((cite_name(e), e.get("year")), []).append(k)
    for keys in groups.values():
        if len(keys) > 1:
            for i, k in enumerate(keys):
                bib[k]["year"] = f"{bib[k]['year']}{chr(ord('a') + i)}"


def main() -> None:
    src = Path(sys.argv[1]).resolve()
    bib = parse_bib(src.parent / "references.bib")
    disambiguate(bib)
    text = src.read_text(encoding="utf-8")
    head = ""
    fm = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if fm:
        meta = dict(re.findall(r'(\w+):\s*"(.*)"', fm.group(1)))
        head = f'<div class="title">{meta.get("title", "")}</div><div class="subtitle">{meta.get("subtitle", "")}</div>'
        text = text[fm.end():]
    text, cited = resolve(text, bib)
    refs = sorted(cited, key=lambda k: (cite_name(bib[k]).lower(), bib[k].get("year", "")))
    body = markdown.markdown(text, extensions=["extra"])
    body += '<div class="refs">' + "".join(f"<p>{ref_entry(bib[k])}</p>" for k in refs) + "</div>"
    html = src.with_suffix(".html")
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head>"
                    f"<body>{head}{body}</body></html>", encoding="utf-8")
    pdf = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else src.with_suffix(".pdf")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    print(f"{len(cited)} references cited; written {html} and {pdf}")


if __name__ == "__main__":
    main()
