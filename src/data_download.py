"""Download the official UCI Beijing Multi-Site Air Quality archive (dataset 501).

Writes data/raw/<zip>, extracts nested archives under data/raw/extracted/, and records
provenance (URL, file names, sizes, SHA-256) in results/REAL_UCI/data_provenance.json.

    python -m src.data_download [--force]
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from .utils import load_config, path, results_dir, run_metadata, setup_logging, sha256_file, write_json, log

MANUAL_INSTRUCTIONS = """
Automatic download failed. To download manually:
  1. Open {page}
  2. Click "Download" (file: beijing+multi+site+air+quality+data.zip).
  3. Save it as: {target}
  4. Re-run:  python -m src.data_download
The script will then extract the nested archives and record SHA-256 hashes.
"""


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> list[Path]:
    """Extract members, refusing any path that escapes dest (zip-slip)."""
    dest = dest.resolve()
    out = []
    for m in zf.infolist():
        target = (dest / m.filename).resolve()
        if not str(target).startswith(str(dest)):
            raise RuntimeError(f"unsafe path in archive: {m.filename}")
        if m.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        out.append(target)
    return out


def extract_nested(zip_path: Path, dest: Path) -> list[Path]:
    """Extract zip_path into dest, then recursively extract any inner .zip files."""
    files = []
    with zipfile.ZipFile(zip_path) as zf:
        extracted = _safe_extract(zf, dest)
    for f in extracted:
        if f.suffix.lower() == ".zip":
            inner_dest = f.with_suffix("")
            files.extend(extract_nested(f, inner_dest))
        files.append(f)
    return files


def download(url: str, target: Path, timeout: int = 120) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AirDrift-course-project/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(target)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="re-download even if the zip exists")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    raw = path(cfg, "raw_dir")
    zip_path = raw / cfg["data"]["zip_name"]
    url = cfg["data"]["source_url"]

    downloaded_now = False
    if args.force or not zip_path.exists():
        log.info("downloading %s", url)
        try:
            download(url, zip_path)
            downloaded_now = True
        except Exception as exc:
            log.error("download failed: %s", exc)
            print(MANUAL_INSTRUCTIONS.format(page=cfg["data"]["dataset_page"], target=zip_path))
            return 2
    else:
        log.info("using existing %s", zip_path)

    if not zipfile.is_zipfile(zip_path):
        log.error("%s is not a valid zip archive", zip_path)
        print(MANUAL_INSTRUCTIONS.format(page=cfg["data"]["dataset_page"], target=zip_path))
        return 2

    dest = raw / "extracted"
    if dest.exists():
        shutil.rmtree(dest)
    files = extract_nested(zip_path, dest)
    csvs = sorted(f for f in files if f.suffix.lower() == ".csv")
    log.info("extracted %d files (%d CSV)", len(files), len(csvs))

    def rec(p: Path) -> dict:
        return {"name": p.name, "relative_path": p.relative_to(raw).as_posix(),
                "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    prov = {
        "dataset": "UCI Beijing Multi-Site Air Quality (dataset 501)",
        "dataset_page": cfg["data"]["dataset_page"],
        "source_url": url,
        "license_note": "UCI ML Repository; CC BY 4.0 per dataset page (verify on page)",
        "downloaded_now": downloaded_now,
        "zip_mtime_utc": dt.datetime.fromtimestamp(zip_path.stat().st_mtime, dt.timezone.utc).isoformat(),
        "archive": rec(zip_path),
        "inner_archives": [rec(f) for f in sorted(files) if f.suffix.lower() == ".zip"],
        "station_csv_files": [rec(f) for f in csvs if fnmatch.fnmatch(f.name, cfg["data"]["csv_glob"])],
        "extraneous_files": [rec(f) for f in sorted(files)
                             if f.suffix.lower() != ".zip" and not fnmatch.fnmatch(f.name, cfg["data"]["csv_glob"])],
        "extraneous_note": ("Files in the official archive that are not PRSA station files. They are recorded "
                            "for provenance and never read by the pipeline."),
        "n_station_csv_files": sum(fnmatch.fnmatch(f.name, cfg["data"]["csv_glob"]) for f in csvs),
        "meta": run_metadata(cfg, "data_download"),
    }
    out = write_json(prov, results_dir(cfg) / "data_provenance.json")
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
