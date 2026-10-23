# LaTeX Engine Binaries

This directory is an **optional** place for a self-contained `tectonic` binary.
It is not required — the backend uses whatever TeX engine it can find.

## Engine Priority

`pdflatex` is the preferred engine (`LATEX_ENGINE`, default `pdflatex`).
The compiler tries engines in this order:

1. `LATEX_ENGINE` on system PATH — **`pdflatex` by default**
2. `xelatex` on system PATH
3. `lualatex` on system PATH
4. `backend/bin/tectonic.exe` (Windows) or `backend/bin/tectonic` (Linux/Mac)
5. **TeXlive.net HTTP API** — zero-install cloud fallback

If an engine is missing a `.sty` package, the compiler automatically falls
through to the next engine instead of failing (GPT cannot install packages).

## Install pdflatex (recommended)

Install a TeX distribution so `pdflatex` is on PATH:

| Platform | Command |
|---|---|
| Windows | `winget install MiKTeX.MiKTeX` |
| Debian/Ubuntu | `apt-get install -y texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended` |
| macOS | `brew install --cask mactex-no-gui` |

Verify:

```bash
pdflatex --version
```

MiKTeX is recommended on Windows because its package manager installs missing
`.sty` files on the fly — the resume templates use `fontawesome5`, `titlesec`,
`microtype`, `multicol`, etc., which are not part of a minimal TeX install.

## Optional: Tectonic

Tectonic is a single-binary XeTeX engine that auto-downloads missing packages.
Drop it here as a fallback for machines without a TeX distribution.

### Windows
Download `tectonic-x86_64-pc-windows-msvc.zip` from:
https://github.com/tectonic-typesetting/tectonic/releases/latest

Extract and place `tectonic.exe` in this directory:
```
backend/bin/tectonic.exe
```

### Linux / Mac
Download the appropriate archive from:
https://github.com/tectonic-typesetting/tectonic/releases/latest

Extract and place `tectonic` in this directory:
```
backend/bin/tectonic
chmod +x backend/bin/tectonic
```

## Cloud fallback

The TeXlive.net fallback works without any binary — it sends the LaTeX source
to a free public compile server and returns the PDF. It is slower (~3-30s) and
has rate limits, so a local engine is recommended for production.
