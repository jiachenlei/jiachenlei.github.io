#!/usr/bin/env python3
"""Build the static portfolio and its LaTeX notes using TeX Live and Ghostscript."""
from __future__ import annotations

import datetime
import html
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MARKER = "<!-- GENERATED LATEX NOTES -->"
ENGINES = {"pdflatex": "-pdf", "lualatex": "-lualatex", "xelatex": "-xelatex"}


def read_config(folder):
    path = folder / "note.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("note.json must contain a JSON object")
    for key in ("entry", "engine", "title", "summary", "date"):
        if key in data and (not isinstance(data[key], str) or not data[key].strip()):
            raise ValueError(f"note.json field {key!r} must be a nonempty string")
    if "date" in data:
        data["date"] = datetime.date.fromisoformat(data["date"]).isoformat()
    return data


def entry_file(folder, config):
    if "entry" in config:
        entry = (folder / config["entry"]).resolve()
        if not entry.is_relative_to(folder) or not entry.is_file() or entry.suffix.lower() != ".tex":
            raise ValueError("entry must name a .tex file inside this note's folder")
        return entry
    if (folder / "main.tex").is_file():
        return folder / "main.tex"
    candidates = []
    for file in sorted(folder.glob("*.tex")):
        if re.search(r"^\s*\\documentclass\b", file.read_text(encoding="utf-8", errors="replace"), re.M):
            candidates.append(file)
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError("provide main.tex, one top-level document with a documentclass, or an entry in note.json")


def compile_note(folder, target):
    config = read_config(folder)
    entry = entry_file(folder, config)
    source = entry.read_text(encoding="utf-8", errors="replace")
    directive = re.search(r"^\s*%\s*!\s*TeX\s+program\s*=\s*([\w-]+)", source, re.I | re.M)
    engine = config.get("engine", directive.group(1) if directive else "pdflatex").lower()
    if engine not in ENGINES:
        raise ValueError(f"unsupported engine {engine!r}. Choose pdflatex, lualatex, or xelatex")
    plain_title = re.search(r"^\s*\\title\s*\{([^{}\\%$]+)\}", source, re.M)
    default_title = plain_title.group(1) if plain_title else folder.name.replace("-", " ").replace("_", " ")
    title = config.get("title", " ".join(default_title.split()))
    target.mkdir(parents=True)
    pdf = target / "note.pdf"

    with tempfile.TemporaryDirectory() as temp:
        project = Path(temp) / "source"
        shutil.copytree(folder, project)
        working_entry = project / entry.relative_to(folder)
        # A fresh output directory prevents uploaded auxiliary files from skipping a compilation.
        result = Path(temp) / "compiled"
        result.mkdir()
        env = os.environ.copy()
        if engine == "lualatex":
            # The temporary note directory is writable even in read-only TeX installations.
            env.setdefault("TEXMFCACHE", ".")
        for variable in ("TEXINPUTS", "BIBINPUTS", "BSTINPUTS"):
            env[variable] = os.pathsep.join((".", str(project) + "//", env.get(variable, "")))
        subprocess.run(
            ["latexmk", "-norc", ENGINES[engine], "-interaction=nonstopmode", "-halt-on-error",
             "-file-line-error", "-no-shell-escape", "-outdir=" + str(result), "./" + working_entry.name],
            cwd=working_entry.parent, env=env, check=True,
        )
        shutil.copyfile(result / (entry.stem + ".pdf"), pdf)

    subprocess.run(
        ["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dUseCropBox", "-sDEVICE=png16m",
         "-r144", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
         "-sOutputFile=" + str(target / "page-%04d.png"), str(pdf)],
        check=True,
    )
    pages = sorted(target.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[1]))
    if not pages:
        raise ValueError("the PDF has no rendered pages")

    prefix = "notes/" + quote(folder.name, safe="") + "/"
    safe_title = html.escape(title)
    total = len(pages)
    length = f'{total} page' if total == 1 else f'{total} pages'
    figures = []
    for n, page in enumerate(pages, 1):
        with page.open("rb") as image:
            image.seek(16)
            width, height = struct.unpack(">II", image.read(8))
        caption = f"<figcaption>Page {n} of {total}</figcaption>" if total > 1 else ""
        figures.append(
            f'<figure><img src="{prefix}{page.name}" width="{width}" height="{height}" loading="lazy" '
            f'alt="{safe_title}, typeset page {n} of {total}">{caption}</figure>'
        )
    date = config.get("date", "")
    date_markup = f'<time datetime="{date}">{date}</time> · ' if date else ""
    summary = f'<p>{html.escape(config["summary"])}</p>' if "summary" in config else ""
    article = f"""
<article class="reading-note typeset-note">
  <p class="note-meta">{date_markup}PDF · {length}</p>
  <h3>{safe_title}</h3>{summary}
  <details class="typeset-reader">
    <summary>Read note</summary>
    <div class="pdf-tools"><a class="text-link" href="{prefix}note.pdf" download="{html.escape(folder.name)}.pdf">Download PDF</a></div>
    <div class="note-pages">{''.join(figures)}</div>
  </details>
</article>"""
    return date, article


def index_gallery(staging):
    page = staging / "gallery.html"
    if not page.is_file():
        return
    html = page.read_text(encoding="utf-8")
    marker = '<script type="application/json" id="gallery-index">'
    before, opening, rest = html.partition(marker)
    if not opening:
        return  # An independently authored gallery needs no index.
    original, closing, after = rest.partition("</script>")
    if not closing:
        raise ValueError("gallery.html has an unclosed gallery-index script")
    index = json.loads(original)
    folders = index["folders"]
    if not isinstance(folders, list) or not all(isinstance(f, str) for f in folders):
        raise ValueError("gallery-index folders must be a list of directory names")

    formats = {".avif", ".gif", ".jpg", ".jpeg", ".jfif", ".png", ".webp"}
    photos = set()
    for folder in folders:
        relative = Path(folder)
        if not relative.parts or relative.is_absolute() or any(part.startswith(".") for part in relative.parts):
            raise ValueError(f"Gallery folder must be a relative, visible site directory: {folder!r}")
        for item in (staging / relative).rglob("*"):
            path = item.relative_to(staging)
            if item.suffix.lower() in formats and item.is_file() and not any(p.startswith(".") for p in path.parts):
                photos.add(path.as_posix())

    index["photos"] = sorted(photos)
    data = json.dumps(index, ensure_ascii=False).replace("<", "\\u003c")
    page.write_text(before + opening + data + closing + after, encoding="utf-8")
    print(f"Indexed {len(photos)} gallery photos.")


class VisitorTable(HTMLParser):
    """Read aggregate counts from the public Flag Counter country table."""

    def __init__(self):
        super().__init__()
        self.countries = {}
        self.cells = []
        self.code = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells = []
            self.code = None
        elif tag == "td":
            self.cells.append("")
        elif tag == "a":
            match = re.search(r"/detail30/([A-Za-z0-9-]+)/", dict(attrs).get("href") or "")
            if match:
                self.code = match.group(1).lower()

    def handle_data(self, data):
        if self.cells:
            self.cells[-1] += data

    def handle_endtag(self, tag):
        if tag != "tr" or not self.code or len(self.cells) < 5:
            return
        name = self.cells[3].strip()
        visitors = self.cells[4].strip().replace(",", "")
        if name and visitors.isdecimal():
            self.countries[self.code] = {"name": name, "visitors": int(visitors), "code": self.code}


def add_visitor_totals(staging):
    # Only the small, live page-view counter records visits.
    script = staging / "visitors.js"
    if not script.exists() or os.environ.get("GITHUB_ACTIONS") != "true":
        return
    source = script.read_text(encoding="utf-8")
    marker = "/* VISITOR_TOTALS */ null"
    match = re.search(r'https://s05\.flagcounter\.com/countries/[A-Za-z0-9]+/', source)
    if not match or marker not in source:
        return
    try:
        with urlopen(match.group(), timeout=10) as response:
            report = response.read(1_000_000).decode("utf-8", errors="replace")
    except (OSError, HTTPException) as error:
        print(f"Visitor snapshot unavailable ({error}). Keeping the live counter and report link.")
        return
    table = VisitorTable()
    table.feed(report)
    if not table.countries:
        print("Country totals unavailable. Keeping the live counter and report link.")
        return
    snapshot = {
        "date": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
        "countries": sorted(table.countries.values(), key=lambda row: -row["visitors"]),
    }
    data = json.dumps(snapshot).replace("<", "\\u003c")
    script.write_text(source.replace(marker, data), encoding="utf-8")


def build():
    home = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    if home.count(MARKER) != 1:
        raise ValueError(f"site/index.html needs exactly one {MARKER} marker")

    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".pages-build-") as temp:
        staging = Path(temp) / "site"
        staging.mkdir()
        # Carry existing GitHub Pages URLs into the redesigned portfolio.
        for legacy in ("static", "blog"):
            if (ROOT / legacy).is_dir():
                shutil.copytree(ROOT / legacy, staging / legacy)
        for page in ROOT.glob("*.html"):
            if page.name not in ("index.html", "template.html"):
                shutil.copy2(page, staging / page.name)
        if (ROOT / "CNAME").is_file():
            shutil.copy2(ROOT / "CNAME", staging / "CNAME")
        shutil.copytree(ROOT / "site", staging, dirs_exist_ok=True)
        index_gallery(staging)
        add_visitor_totals(staging)
        notes = []
        inputs = ROOT / "notes"
        for folder in sorted(inputs.iterdir()) if inputs.is_dir() else []:
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            print(f"Building note: {folder.name}", flush=True)
            try:
                notes.append(compile_note(folder, staging / "notes" / folder.name))
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(f"notes/{folder.name}: {exc}") from exc
        notes.sort(key=lambda item: item[0], reverse=True)
        (staging / "index.html").write_text(home.replace(MARKER, "\n".join(card for _, card in notes)), encoding="utf-8")
        (staging / ".nojekyll").touch()

        output = ROOT / "_site"
        if output.exists():
            output.rename(Path(temp) / "previous")
        staging.rename(output)
    print(f"Built {len(notes)} LaTeX note(s) into _site/.")


if __name__ == "__main__":
    try:
        build()
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))
