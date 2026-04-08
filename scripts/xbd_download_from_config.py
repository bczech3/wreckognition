#!/usr/bin/env python3
"""
Download, verify, merge, and optionally extract the xBD/xView2 GeoTIFF dataset
using a config file for the signed part URLs.

Why this script exists:
- The official xView2 download page serves large files in multiple parts.
- Links are signed and can go stale.
- The recommended workflow is download -> verify SHA1 -> merge -> extract.
- Keeping the current signed URLs in a config file is easier than passing each
  one on the command line every time.

Expected config layout (JSON or TOML):
{
  "part_urls": {
    "aa": "https://...xview2_geotiff.tgz.part-aa?...",
    "ab": "https://...xview2_geotiff.tgz.part-ab?...",
    "ac": "https://...xview2_geotiff.tgz.part-ac?...",
    "ad": "https://...xview2_geotiff.tgz.part-ad?...",
    "ae": "https://...xview2_geotiff.tgz.part-ae?...",
    "af": "https://...xview2_geotiff.tgz.part-af?..."
  },
  "geotransforms_url": "https://...xbd_geotransforms.tar.gz?..."
}

Example:
python xbd_download_from_config.py \
  --config ./xbd_links.json \
  --dest /data/xbd \
  --extract
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None


PART_SHA1 = {
    "aa": "881ed94d1060c91e64c8eae438dfce492a21d9a9",
    "ab": "4064dddc9aa05f786a3a6f70dd4ca86d79dd9e3a",
    "ac": "0cfdf761e6f77ac5c423d9fb0927c3f8f8ac43da",
    "ad": "44a39a7c4a80d386fb71ced95caee040126bb405",
    "ae": "7fb96fac1d009b6a213d4efef2fbf5f1a475a554",
    "af": "2ccbd04c4b2e27f8d948de734f661ec0c9d81152",
}

ARCHIVE_SHA1 = "6eae3baddf86796c15638682a6432e3e6223cb39"
GEOTRANSFORMS_SHA1 = "0b3bda08084ac102d8b540261ebbba0094203a2f"

PART_ORDER = ["aa", "ab", "ac", "ad", "ae", "af"]
ARCHIVE_NAME = "xview2_geotiff.tgz"
GEOTRANSFORMS_NAME = "xbd_geotransforms.tar.gz"


class DownloadError(RuntimeError):
    pass


def sha1sum(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def format_bytes(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


def get_remote_size(url: str, timeout: int = 60) -> Optional[int]:
    req = Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length is not None else None
    except Exception:
        return None


def download_file(
    url: str,
    dest: Path,
    retries: int = 3,
    timeout: int = 120,
    chunk_size: int = 8 * 1024 * 1024,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)

    existing_size = dest.stat().st_size if dest.exists() else 0
    remote_size = get_remote_size(url, timeout=timeout)

    if remote_size is not None and existing_size == remote_size and existing_size > 0:
        print(f"[skip] {dest.name} already downloaded ({format_bytes(existing_size)})")
        return

    for attempt in range(1, retries + 1):
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            mode = "wb"
            if dest.exists() and dest.stat().st_size > 0:
                existing_size = dest.stat().st_size
                headers["Range"] = f"bytes={existing_size}-"
                mode = "ab"
                print(f"[resume] {dest.name} from byte {existing_size}")
            else:
                existing_size = 0
                print(f"[download] {dest.name}")

            req = Request(url, headers=headers)
            with urlopen(req, timeout=timeout) as resp, dest.open(mode) as out:
                resumed = resp.status == 206
                if not resumed and existing_size > 0:
                    out.close()
                    dest.unlink(missing_ok=True)
                    print(f"[retry] server ignored resume for {dest.name}, restarting from scratch")
                    return download_file(
                        url,
                        dest,
                        retries=retries,
                        timeout=timeout,
                        chunk_size=chunk_size,
                    )

                total_size = remote_size
                downloaded = dest.stat().st_size if dest.exists() else 0
                last_report = time.time()
                started = time.time()

                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)

                    now = time.time()
                    if now - last_report >= 2:
                        if total_size:
                            pct = 100.0 * downloaded / total_size
                            print(
                                f"  {dest.name}: {pct:6.2f}%  "
                                f"({format_bytes(downloaded)} / {format_bytes(total_size)})"
                            )
                        else:
                            print(f"  {dest.name}: {format_bytes(downloaded)}")
                        last_report = now

                elapsed = time.time() - started
                print(f"[done] {dest.name} in {elapsed / 60:.1f} min")
                return

        except (HTTPError, URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f"[warn] attempt {attempt}/{retries} failed for {dest.name}: {e}")
            if attempt == retries:
                raise DownloadError(f"Failed to download {dest.name}") from e
            time.sleep(2 * attempt)


def verify_file(path: Path, expected_sha1: str) -> None:
    print(f"[verify] {path.name}")
    actual = sha1sum(path)
    if actual != expected_sha1:
        raise DownloadError(
            f"SHA1 mismatch for {path.name}: expected {expected_sha1}, got {actual}"
        )
    print(f"[ok] {path.name} SHA1 matched")


def merge_parts(parts: Iterable[Path], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[merge] -> {output_path}")
    with output_path.open("wb") as out:
        for part in parts:
            print(f"  adding {part.name}")
            with part.open("rb") as src:
                shutil.copyfileobj(src, out, length=16 * 1024 * 1024)
    print(f"[done] merged archive created: {output_path}")


def is_within_directory(parent: Path, child: Path) -> bool:
    try:
        return os.path.commonpath([str(parent), str(child)]) == str(parent)
    except ValueError:
        return False


def extract_tgz(archive_path: Path, dest_dir: Path) -> None:
    print(f"[extract] {archive_path.name} -> {dest_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    base_dir = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (dest_dir / member.name).resolve(strict=False)
            if not is_within_directory(base_dir, member_path):
                raise DownloadError(
                    f"Unsafe archive member path detected while extracting {archive_path.name}: "
                    f"{member.name}"
                )
        tar.extractall(path=dest_dir)
    print(f"[done] extracted {archive_path.name}")


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise DownloadError(f"Config file does not exist: {config_path}")

    suffix = config_path.suffix.lower()
    if suffix == ".json":
        with config_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    elif suffix == ".toml":
        if tomllib is None:
            raise DownloadError(
                "TOML config requires Python 3.11+ (tomllib) or switching to a JSON config."
            )
        with config_path.open("rb") as f:
            data = tomllib.load(f)
    else:
        raise DownloadError(
            f"Unsupported config format for {config_path.name}. Use .json or .toml."
        )

    if not isinstance(data, dict):
        raise DownloadError("Config file must contain a top-level object/dictionary.")
    return data


def nested_mapping(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key, {})
    return value if isinstance(value, Mapping) else {}


def get_part_url(config: Mapping[str, Any], suffix: str) -> Optional[str]:
    containers = [
        nested_mapping(config, "part_urls"),
        nested_mapping(config, "parts"),
        nested_mapping(config, "urls"),
    ]
    keys = [
        suffix,
        f"part_{suffix}",
        f"url_{suffix}",
    ]

    for container in containers:
        for key in keys:
            value = container.get(key)
            if value:
                return str(value)

    direct_keys = [f"url_{suffix}", suffix]
    for key in direct_keys:
        value = config.get(key)
        if value:
            return str(value)

    return None


def get_geotransforms_url(config: Mapping[str, Any]) -> Optional[str]:
    containers = [
        nested_mapping(config, "urls"),
        nested_mapping(config, "metadata"),
    ]
    keys = ["geotransforms", "geotransforms_url", "url_geotransforms"]
    for container in containers:
        for key in keys:
            value = container.get(key)
            if value:
                return str(value)

    for key in ("geotransforms_url", "url_geotransforms"):
        value = config.get(key)
        if value:
            return str(value)
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download the xBD/xView2 full GeoTIFF dataset from a config file"
    )
    p.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to a JSON or TOML config file containing the signed download URLs",
    )
    p.add_argument("--dest", type=Path, default=Path("./xbd_data"), help="Output directory")
    p.add_argument("--extract", action="store_true", help="Extract the merged tgz archive")
    p.add_argument(
        "--download-geotransforms",
        action="store_true",
        help="Also download the separate geotransforms metadata archive",
    )
    p.add_argument(
        "--skip-merge",
        action="store_true",
        help="Download and verify parts only, do not merge into one tgz",
    )
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA1 verification",
    )
    p.add_argument(
        "--force-remerge",
        action="store_true",
        help="Recreate the merged archive even if it already exists",
    )
    p.add_argument(
        "--max-parts",
        type=int,
        default=None,
        help="Limit number of parts to download, for example 1 for a quick test run",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)

    dest = args.dest.resolve()
    parts_dir = dest / "parts"
    extract_dir = dest / "extracted"
    archive_path = dest / ARCHIVE_NAME

    urls: Dict[str, str] = {}
    missing = []
    for suffix in PART_ORDER:
        url = get_part_url(config, suffix)
        if not url:
            missing.append(suffix)
        else:
            urls[suffix] = url

    if missing:
        print(
            "Missing signed download URLs for parts: " + ", ".join(missing),
            file=sys.stderr,
        )
        print(
            "Add them to the config file under part_urls (or equivalent supported keys).",
            file=sys.stderr,
        )
        return 2

    if args.max_parts is not None:
        if args.max_parts < 1:
            raise DownloadError("--max-parts must be at least 1")
        selected_parts = PART_ORDER[: args.max_parts]
        print(f"Downloading only first {len(selected_parts)} part(s): {', '.join(selected_parts)}")
    else:
        selected_parts = PART_ORDER

    print(f"Config: {config_path}")
    print(f"Destination: {dest}")
    print("Starting xBD full GeoTIFF download workflow")

    part_paths = []
    for suffix in selected_parts:
        filename = f"{ARCHIVE_NAME}.part-{suffix}"
        part_path = parts_dir / filename
        part_paths.append(part_path)
        download_file(urls[suffix], part_path)
        if not args.skip_verify:
            verify_file(part_path, PART_SHA1[suffix])

    full_download = len(selected_parts) == len(PART_ORDER)

    if not args.skip_merge:
        if not full_download:
            print("[skip] merge skipped because not all parts were downloaded")
        else:
            if archive_path.exists() and not args.force_remerge:
                print(f"[skip] merged archive already exists: {archive_path}")
            else:
                merge_parts(part_paths, archive_path)

            if not args.skip_verify:
                verify_file(archive_path, ARCHIVE_SHA1)

            if args.extract:
                extract_tgz(archive_path, extract_dir)

    if args.download_geotransforms:
        geo_url = get_geotransforms_url(config)
        if not geo_url:
            raise DownloadError(
                "--download-geotransforms was set but no geotransforms URL was found in the config"
            )
        geo_path = dest / GEOTRANSFORMS_NAME
        download_file(geo_url, geo_path)
        if not args.skip_verify:
            verify_file(geo_path, GEOTRANSFORMS_SHA1)
        if args.extract:
            extract_tgz(geo_path, extract_dir / "geotransforms")

    print("\nAll done.")
    print("Recommended next step: inspect the extracted directory structure and wire it into your dataset loader.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except DownloadError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
