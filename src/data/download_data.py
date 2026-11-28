"""Explicit, opt-in official dataset downloader and SHA-256 verifier for TRMC-GAD.

NEVER downloads large datasets automatically on import. Requires explicit CLI invocation.
Does not bundle unauthorized datasets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from src.data.elliptic_pp import ELLIPTIC_PP_GDRIVE_URL, ELLIPTIC_PP_REPO_URL
from src.data.wikipedia import WIKIPEDIA_OFFICIAL_URL


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_wikipedia(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_csv = dest_dir / "wikipedia.csv"
    print(f"[download] Fetching {WIKIPEDIA_OFFICIAL_URL} -> {out_csv}")
    urllib.request.urlretrieve(WIKIPEDIA_OFFICIAL_URL, out_csv)
    digest = sha256_file(out_csv)
    meta = {
        "dataset": "wikipedia",
        "url": WIKIPEDIA_OFFICIAL_URL,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "size_bytes": out_csv.stat().st_size,
        "sha256": digest,
    }
    (dest_dir / "wikipedia_download_receipt.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[download] Done. size={meta['size_bytes']} bytes, sha256={digest}")
    return out_csv


def verify_elliptic_pp(dest_dir: Path) -> int:
    required = [
        "wallets_classes.csv",
        "txs_features.csv",
        "AddrTx_edgelist.csv",
        "TxAddr_edgelist.csv",
    ]
    missing = [f for f in required if not (dest_dir / f).exists()]
    if missing:
        print(
            "[elliptic_pp] Elliptic++ CSVs are hosted on Google Drive by the authors:\n"
            f"  Repo:  {ELLIPTIC_PP_REPO_URL}\n"
            f"  Drive: {ELLIPTIC_PP_GDRIVE_URL}\n"
            f"  Place the extracted files into: {dest_dir.resolve()}\n"
            f"  Missing required causal files: {missing}",
            file=sys.stderr,
        )
        return 2
    receipt = {
        "dataset": "elliptic_pp_actors",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            f: {"size_bytes": (dest_dir / f).stat().st_size, "sha256": sha256_file(dest_dir / f)}
            for f in required
        },
    }
    (dest_dir / "elliptic_pp_verify_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TRMC-GAD explicit dataset downloader/verifier")
    parser.add_argument("--dataset", choices=["wikipedia", "elliptic_pp_actors"], required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    args = parser.parse_args()
    dest = Path(args.data_dir)
    if args.dataset == "wikipedia":
        download_wikipedia(dest)
        return 0
    return verify_elliptic_pp(dest)


if __name__ == "__main__":
    raise SystemExit(main())
