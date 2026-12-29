"""Download and verify the four open-licensed scene archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def download(url: str, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as out:
        total = int(response.headers.get("Content-Length", "0"))
        done = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"  {done / 1e6:.1f}/{total / 1e6:.1f} MB", end="\r")
    print()
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="check downloaded archives and extracted scene files without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="redownload even when a valid archive already exists",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    assets_dir = here / "assets"
    manifest_path = assets_dir / "assets_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    failed = False
    for item in manifest["assets"]:
        zip_path = assets_dir / item["zip"]
        scene_xml = assets_dir / item["extracted_scene_xml"]

        if args.force and zip_path.exists():
            zip_path.unlink()

        if not zip_path.exists():
            if args.verify_only:
                print(f"missing archive: {zip_path}")
                failed = True
                continue
            download(item["url"], zip_path)

        actual_hash = sha256_file(zip_path)
        if actual_hash != item["sha256"]:
            print(
                f"hash mismatch: {zip_path}\n"
                f"  expected {item['sha256']}\n"
                f"  actual   {actual_hash}"
            )
            failed = True
            continue

        if not scene_xml.exists():
            if args.verify_only:
                print(f"missing extracted scene: {scene_xml}")
                failed = True
                continue
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(assets_dir)

        if not scene_xml.exists():
            print(f"archive did not produce expected scene: {scene_xml}")
            failed = True
            continue

        print(
            f"ok: {item['scene']} | {item['license']} | "
            f"{zip_path.stat().st_size} bytes | {item['sha256'][:16]}..."
        )

    if failed:
        print("asset verification failed")
        return 1
    print("all four scene assets verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
