# Jiachen Lei’s academic website

Each folder in `notes/` holds one LaTeX document and its local dependencies. On a push to `master`, GitHub Actions compiles the notes, rebuilds the homepage, and deploys the resulting static files to GitHub Pages. Readers can expand **Read note** on the homepage or download the original typeset PDF.

## Set up GitHub Pages once

1. Extract this package into the root of your existing `jiachenlei/jiachenlei.github.io` checkout. Include the hidden `.github/workflows/pages.yml` file. The build takes the redesigned homepage from `site/index.html` and copies the existing gallery, blog, and static media from the checkout.
2. In the repository, open **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**.
3. Commit the extracted files and push to `master`. The **Publish academic website** run appears under **Actions**. You can also run it manually there. A successful deploy updates https://jiachenlei.github.io/.

## Upload a note

For a note named “Sampling trajectories”, create a folder named `notes/sampling-trajectories/`. Put the main document and its dependencies inside it, preserving paths used by the document.

| File in the note folder | Purpose |
| --- | --- |
| `main.tex` | The document to compile |
| `mynotes.sty` | Your custom style, loaded by `\usepackage{mynotes}` |
| `figures/trajectory.pdf` | A figure, loaded by `\includegraphics{figures/trajectory.pdf}` |
| `references.bib` | A bibliography, if used |
| `note.json` | Optional homepage text and build settings |

On GitHub, open the repository’s `notes` directory, choose **Add file → Upload files**, and drag in the entire `sampling-trajectories` folder. Commit to the deployment branch or merge the change into it. Editing or removing a note folder updates the homepage on the next successful build.

For a working starting point, copy `notes/attention-scaling/`. Its `researchnote.sty` sets the page dimensions, margins, heading treatment, and link color. The example contains real equations and a PDF reference link.

## Document settings

The default engine is pdfLaTeX. You can select XeLaTeX or LuaLaTeX with a first-line directive such as `% !TeX program = xelatex`. A local `.sty` or `.cls` can sit beside the document or in a subdirectory. The build includes each note folder recursively in TeX’s search paths. Bibliographies and cross-references are resolved by latexmk.

A folder with `main.tex` needs no metadata. If the document has another name, the build finds a single top-level `.tex` file containing `\documentclass`. When the document has a simple `\title{...}`, that becomes its homepage title. Otherwise the folder name supplies the title.

For richer display text, a different entry file, or a specific engine, add any of these fields to `note.json`:

```json
{
  "title": "Sampling trajectories",
  "summary": "A worked example of how a denoising trajectory bends during sampling.",
  "date": "2026-12-05",
  "entry": "paper.tex",
  "engine": "lualatex"
}
```

Dated LaTeX notes appear newest first within the generated list, followed by undated notes in folder order. Use plain text for homepage metadata and LaTeX for the document itself.

## Build locally

Install Python 3.9 or newer, TeX Live with latexmk, and Ghostscript. From the repository root run

```sh
python3 scripts/build.py
python3 -m http.server 8000 --directory _site
```

Open [the local website](http://localhost:8000/) and scroll to **Research notes**. The build creates a PDF and a high-resolution preview of each page under `_site/notes/`. GitHub deploys only the generated site. If the repository is public, source files committed there are also public.

The workflow installs the listed TeX Live packages on Ubuntu. For a style that requires an additional system font or language package, add that dependency to the install step in `.github/workflows/pages.yml`. Shell escape is disabled. Build errors identify the note folder, and deployment runs only after a successful build.

## Edit the portfolio

Edit the homepage, publication index, and styles in `site/`. Keep the `<!-- GENERATED LATEX NOTES -->` marker inside the homepage’s research notes section. The build inserts the generated entries there. The existing top navigation contains Overview and Publications.

[GitHub Pages workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages) · [latexmk documentation](https://ctan.org/pkg/latexmk)
