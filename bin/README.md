# LaTeX Engine Binaries

Place a self-contained `tectonic` binary here for local compilation.
When present, it takes priority over all other engines.

## Download Tectonic (recommended)

Tectonic is a single-binary XeTeX engine that auto-downloads any missing
LaTeX packages on first use. No TeX Live installation required.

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

## Engine Priority

The compiler tries engines in this order:

1. `backend/bin/tectonic.exe` or `backend/bin/tectonic`  ← **best**
2. `tectonic` on system PATH
3. `xelatex` on system PATH
4. `pdflatex` on system PATH
5. **TeXlive.net HTTP API** ← zero-install cloud fallback (used right now)

The TeXlive.net fallback works without any binary — it sends the LaTeX
source to a free public compile server and returns the PDF. It is slower
(~15-30s) and has rate limits, so downloading Tectonic is recommended
for production use.
