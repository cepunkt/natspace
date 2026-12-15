# SPDX-License-Identifier: Apache-2.0
"""Safe dataset fetcher (HF Hub datasets & external git/directory clones) with executable/pickle blocking."""
from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from natspace.tools.models import compute_file_sha256

_FORBIDDEN_DATA_SUFFIXES = (".pkl", ".pickle", ".bin", ".pt", ".pth", ".py", ".sh", ".so")
_ALLOWED_DATA_PATTERNS = ("*.parquet", "*.jsonl", "*.json", "*.csv", "*.tsv", "*.txt", "*.arrow", "*.md")
DATASET_MANIFEST_FILENAME = "natspace_dataset_manifest.json"


@dataclass(frozen=True)
class DatasetManifest:
    """Pinned dataset snapshot record (`0` executable loader scripts or pickle files)."""

    source: str
    revision: str
    local_dir: str
    files_sha256: dict[str, str]


def assert_safe_dataset_files(dataset_dir: Path) -> list[Path]:
    """Scan `dataset_dir` (excluding `.git`); reject executable/pickle payloads and require >=1 data file."""
    files = sorted(
        p
        for p in dataset_dir.rglob("*")
        if p.is_file() and ".git" not in p.parts and not p.name.startswith(".")
    )
    forbidden = [p.name for p in files if p.name.lower().endswith(_FORBIDDEN_DATA_SUFFIXES)]
    if forbidden:
        raise ValueError(f"Forbidden executable or pickle file(s) in dataset '{dataset_dir}': {forbidden}")
    if not files:
        raise ValueError(f"No data files found in '{dataset_dir}'")
    return files


def write_dataset_manifest(dataset_dir: Path, *, source: str, revision: str = "main") -> DatasetManifest:
    """Audit `dataset_dir` and write `natspace_dataset_manifest.json` with SHA-256 digests."""
    files = assert_safe_dataset_files(dataset_dir)
    digests = {
        p.relative_to(dataset_dir).as_posix(): compute_file_sha256(p)
        for p in files
        if p.name != DATASET_MANIFEST_FILENAME
    }
    manifest = DatasetManifest(source=source, revision=revision, local_dir=str(dataset_dir), files_sha256=digests)
    payload = {"source": source, "revision": revision, "files_sha256": digests}
    (dataset_dir / DATASET_MANIFEST_FILENAME).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest


def pull_hf_dataset(
    repo_id: str,
    datasets_root: Path,
    *,
    revision: str = "main",
    downloader: Callable[..., str] | None = None,
) -> DatasetManifest:
    """Pull tabular/text data files from an HF Hub dataset repo without executing remote `.py` scripts."""
    safe_rel = Path(*[part for part in repo_id.strip("/").split("/") if part not in ("", ".", "..")])
    dest = datasets_root / "hf" / safe_rel
    dest.mkdir(parents=True, exist_ok=True)
    dl_fn = downloader
    if dl_fn is None:
        from huggingface_hub import snapshot_download

        dl_fn = snapshot_download
    dl_fn(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(dest),
        allow_patterns=list(_ALLOWED_DATA_PATTERNS),
        ignore_patterns=[f"*{suf}" for suf in _FORBIDDEN_DATA_SUFFIXES],
    )
    return write_dataset_manifest(dest, source=f"hf://{repo_id}", revision=revision)


def pull_git_or_local_dataset(
    source_url_or_path: str,
    name: str,
    datasets_root: Path,
    *,
    revision: str = "HEAD",
) -> DatasetManifest:
    """Import safe tabular/JSONL files from a local repo path or shallow git clone into `datasets_root/repos/<name>`."""
    safe_name = "".join(ch for ch in name if ch.isalnum() or ch in ("-", "_")).strip("_-")
    if not safe_name:
        raise ValueError("Dataset name must contain alphanumeric characters")
    dest = datasets_root / "repos" / safe_name
    src_path = Path(source_url_or_path)

    if src_path.exists():
        dest.mkdir(parents=True, exist_ok=True)
        for p in src_path.rglob("*"):
            if p.is_file() and ".git" not in p.parts and not p.name.lower().endswith(_FORBIDDEN_DATA_SUFFIXES):
                rel = p.relative_to(src_path)
                (dest / rel.parent).mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest / rel)
    else:
        subprocess.run(["git", "clone", "--depth", "1", source_url_or_path, str(dest)], check=True)
        for bad in dest.rglob("*"):
            if bad.is_file() and ".git" not in bad.parts and bad.name.lower().endswith(_FORBIDDEN_DATA_SUFFIXES):
                bad.unlink()
    return write_dataset_manifest(dest, source=source_url_or_path, revision=revision)
