"""
Download, verify, and unpack the CineMatch catalog bundle from GitHub Releases
(or any HTTPS artifact mirror) during Render build or local setup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional

REQUIRED_FILES = (
    "config.json",
    "manifest.json",
    "catalog_arrays.npz",
    "pq_codes.npy",
    "pq_codebooks.npy",
    "ivf_centroids.npy",
    "ivf_indices.npy",
    "ivf_offsets.npy",
    "search.db",
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest in 4 MB streaming chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_directory_manifest(directory: Path) -> bool:
    """Verify all required files exist and match SHA-256 hashes in manifest.json."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        return False

    for name in REQUIRED_FILES:
        if not (directory / name).exists():
            return False
    if not ((directory / "mood_proj.npz").exists() or (directory / "mood_svd.npz").exists()):
        return False

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files", {})
        for name, meta in files.items():
            target = directory / name
            if not target.exists():
                return False
            expected_size = meta.get("size_bytes")
            expected_sha = meta.get("sha256")
            if expected_size is not None and target.stat().st_size != int(expected_size):
                return False
            if expected_sha and sha256_file(target) != expected_sha:
                return False
        return True
    except Exception:
        return False


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    """Extract tar.gz archive safely, blocking path traversal and symlinks."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing unsafe link in catalog archive: {member.name}")
            target = (dest_resolved / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise ValueError(f"Refusing path traversal member: {member.name}")
        archive.extractall(dest_resolved, filter="data")


def download_file(url: str, dest: Path, expected_sha256: Optional[str] = None, timeout: int = 120) -> None:
    """Download URL via streaming chunks with optional GitHub token and SHA-256 verification."""
    req = urllib.request.Request(url, headers={"User-Agent": "CineMatch-Catalog-Fetcher/3.0"})
    gh_token = os.environ.get("GH_TOKEN", "").strip()
    if gh_token and "github.com" in url:
        req.add_header("Authorization", f"token {gh_token}")

    tmp_path = dest.with_suffix(".part")
    digest = hashlib.sha256()
    bytes_written = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            digest.update(chunk)
            bytes_written += len(chunk)

    actual_sha = digest.hexdigest()
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Bundle SHA-256 mismatch! Expected {expected_sha256}, got {actual_sha}"
        )

    tmp_path.replace(dest)
    print(f"Downloaded {bytes_written / 1024**2:.1f} MB (sha256={actual_sha[:12]}...)")


def package_bundle(model_dir: Path, output_archive: Path) -> Path:
    """Package trained artifacts into a single deterministic tar.gz release asset."""
    if not verify_directory_manifest(model_dir):
        raise RuntimeError(f"Model directory '{model_dir}' failed manifest verification before packaging.")

    output_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = output_archive.with_suffix(".tmp.tar.gz")
    with tarfile.open(tmp_archive, "w:gz", compresslevel=6) as archive:
        for file_path in sorted(model_dir.iterdir()):
            if file_path.is_file() and not file_path.name.endswith(".dat"):
                archive.add(file_path, arcname=file_path.name)
    tmp_archive.replace(output_archive)
    digest = sha256_file(output_archive)
    size_mb = output_archive.stat().st_size / 1024**2
    print(f"Packaged release bundle: {output_archive} ({size_mb:.1f} MB, sha256={digest})")
    return output_archive


def ensure_catalog(
    target_dir: Path,
    bundle_url: Optional[str] = None,
    bundle_sha256: Optional[str] = None,
    smoke_fallback_dir: Optional[Path] = None,
) -> Path:
    """Ensure target_dir contains a verified catalog bundle; download or fallback cleanly."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if verify_directory_manifest(target_dir):
        print(f"Verified existing catalog in {target_dir}")
        return target_dir

    url = (bundle_url or os.environ.get("CATALOG_BUNDLE_URL", "")).strip()
    expected_sha = (bundle_sha256 or os.environ.get("CATALOG_BUNDLE_SHA256", "")).strip() or None

    if url:
        print(f"Fetching CineMatch catalog bundle from {url} ...")
        archive_path = target_dir / "catalog-bundle.tar.gz"
        try:
            download_file(url, archive_path, expected_sha256=expected_sha)
            _safe_extract_tar(archive_path, target_dir)
            archive_path.unlink(missing_ok=True)
            if verify_directory_manifest(target_dir):
                print(f"Successfully verified extracted catalog in {target_dir}")
                return target_dir
            raise RuntimeError("Extracted archive failed manifest checksum verification.")
        except Exception as exc:
            archive_path.unlink(missing_ok=True)
            print(f"Warning: could not fetch remote catalog bundle ({exc}).")

    if smoke_fallback_dir and verify_directory_manifest(smoke_fallback_dir):
        print(f"Using verified fallback catalog in {smoke_fallback_dir}")
        return smoke_fallback_dir

    raise RuntimeError(
        f"No verified catalog found at {target_dir} and no valid fallback or CATALOG_BUNDLE_URL available."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch, verify, or package CineMatch catalog bundles.")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch_p = sub.add_parser("fetch", help="Ensure catalog exists locally, downloading if configured.")
    fetch_p.add_argument("--target-dir", default="./training/models")
    fetch_p.add_argument("--bundle-url", default=None)
    fetch_p.add_argument("--bundle-sha256", default=None)
    fetch_p.add_argument("--smoke-dir", default="./training/models_smoke")

    pkg_p = sub.add_parser("package", help="Package a trained model directory into a Release .tar.gz.")
    pkg_p.add_argument("--model-dir", default="./training/models")
    pkg_p.add_argument("--output", default="./dist/cinematch-catalog-v3.1.tar.gz")

    verify_p = sub.add_parser("verify", help="Verify manifest SHA-256 checksums for a model directory.")
    verify_p.add_argument("--model-dir", default="./training/models")

    args = parser.parse_args()
    if args.command == "fetch":
        resolved = ensure_catalog(
            target_dir=Path(args.target_dir),
            bundle_url=args.bundle_url,
            bundle_sha256=args.bundle_sha256,
            smoke_fallback_dir=Path(args.smoke_dir),
        )
        print(f"Active catalog directory: {resolved}")
    elif args.command == "package":
        package_bundle(Path(args.model_dir), Path(args.output))
    elif args.command == "verify":
        ok = verify_directory_manifest(Path(args.model_dir))
        print(f"Manifest valid: {ok}")
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
