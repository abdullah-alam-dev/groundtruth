"""Build the static GitHub Pages site: the dashboard + a Python bundle that Pyodide runs.

    python scripts/build_site.py [--out _site]

The bundle is a deterministic zip of the groundtruth package, web.py, the corpus, the
golden set, the recorded results, and a prebuilt chunk index (so the browser loads
chunks instead of re-chunking). Nothing is fetched at build time.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
FIXED_TIME = (2026, 1, 1, 0, 0, 0)


def bundle_files() -> list[tuple[Path, str]]:
    from groundtruth.config import Settings
    from groundtruth.ingest import build_chunks

    files: list[Path] = []
    files += sorted((ROOT / "groundtruth").glob("*.py"))
    files.append(ROOT / "web.py")
    files += sorted((ROOT / "corpus").rglob("*.md"))
    files += [ROOT / "evals" / "golden.jsonl", ROOT / "evals" / "baseline.json"]
    files += sorted((ROOT / "evals" / "results").glob("*.json"))
    # Prebuild the chunk cache for the default settings with a throwaway index dir.
    tmp = ROOT / "_site_index_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    _, fp, _ = build_chunks(Settings(), index_dir=tmp)
    out = [(p, p.relative_to(ROOT).as_posix()) for p in files]
    out.append((tmp / f"chunks-{fp}.json", f".gt_index/chunks-{fp}.json"))
    return out


def build(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    buf = io.BytesIO()
    try:
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for path, arc in bundle_files():
                info = zipfile.ZipInfo(arc, FIXED_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                data = path.read_bytes().replace(b"\r\n", b"\n")
                z.writestr(info, data)
    finally:
        shutil.rmtree(ROOT / "_site_index_tmp", ignore_errors=True)
    data = buf.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:12]
    bundle_name = f"groundtruth-{digest}.zip"  # content-addressed: no stale caches after a deploy
    (out_dir / bundle_name).write_bytes(data)
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    config = (f'<script>window.GT_STATIC = {{"pyodide": "{PYODIDE_URL}", '
              f'"bundle": "{bundle_name}", "build": "{digest}"}};</script>\n')
    marker = "<!-- STATIC-CONFIG -->"
    if marker not in html:
        raise SystemExit("static/index.html is missing the STATIC-CONFIG marker")
    (out_dir / "index.html").write_text(html.replace(marker, config), encoding="utf-8", newline="\n")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    shutil.copy(ROOT / "docs" / "dashboard.png", out_dir / "dashboard.png")
    return {"bundle": bundle_name, "bytes": len(data), "build": digest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "_site"))
    args = parser.parse_args()
    info = build(Path(args.out))
    print(f"built {args.out}: {info['bundle']} ({info['bytes']:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
