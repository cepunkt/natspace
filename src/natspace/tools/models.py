# SPDX-License-Identifier: Apache-2.0
"""Safetensors-only model fetcher, pickle-weight blocker, and SHA-256 manifest verifier."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_FORBIDDEN_PICKLE_SUFFIXES = (".bin", ".pkl", ".pickle", ".pt", ".pth", ".ckpt")
_ALLOWED_DOWNLOAD_PATTERNS = (
    "*.safetensors",
    "*.safetensors.index.json",
    "*.json",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "*.jinja",
)
MANIFEST_FILENAME = "natspace_manifest.json"


@dataclass(frozen=True)
class ModelManifest:
    """Pinned local model snapshot record (`0` pickle weights permitted)."""

    repo_id: str
    revision: str
    local_dir: str
    files_sha256: dict[str, str]


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def assert_no_pickle_weights(model_dir: Path) -> list[Path]:
    """Scan `model_dir` recursively; fail loudly on any pickle weight artifact and require >=1 `.safetensors`."""
    files = sorted(p for p in model_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    forbidden = [p.name for p in files if p.name.lower().endswith(_FORBIDDEN_PICKLE_SUFFIXES)]
    if forbidden:
        raise ValueError(f"Forbidden pickle weight file(s) detected in '{model_dir}': {forbidden}")
    safetensors = [p for p in files if p.name.endswith(".safetensors")]
    if not safetensors:
        raise ValueError(f"No '.safetensors' weight files found in '{model_dir}'")
    return files


def write_model_manifest(model_dir: Path, *, repo_id: str, revision: str = "main") -> ModelManifest:
    """Audit `model_dir` for zero pickle files and write `natspace_manifest.json` with SHA-256 digests."""
    files = assert_no_pickle_weights(model_dir)
    digests: dict[str, str] = {}
    for p in files:
        if p.name == MANIFEST_FILENAME:
            continue
        rel = p.relative_to(model_dir).as_posix()
        digests[rel] = compute_file_sha256(p)
    manifest = ModelManifest(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(model_dir),
        files_sha256=digests,
    )
    payload = {
        "repo_id": manifest.repo_id,
        "revision": manifest.revision,
        "files_sha256": manifest.files_sha256,
    }
    (model_dir / MANIFEST_FILENAME).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_model_manifest(model_dir: Path) -> ModelManifest:
    """Verify every pinned file in `natspace_manifest.json` matches disk SHA-256 and zero pickles exist."""
    assert_no_pickle_weights(model_dir)
    m_path = model_dir / MANIFEST_FILENAME
    if not m_path.exists():
        raise FileNotFoundError(f"Missing '{MANIFEST_FILENAME}' in '{model_dir}'")
    raw = json.loads(m_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = dict(raw["files_sha256"])
    for rel, exp_hash in expected.items():
        target = model_dir / rel
        if not target.is_file():
            raise FileNotFoundError(f"Manifest file missing on disk: '{target}'")
        actual = compute_file_sha256(target)
        if actual != exp_hash:
            raise ValueError(f"SHA-256 mismatch for '{rel}': expected {exp_hash}, got {actual}")
    return ModelManifest(
        repo_id=str(raw["repo_id"]),
        revision=str(raw.get("revision", "unknown")),
        local_dir=str(model_dir),
        files_sha256=expected,
    )


def pull_safetensors_model(
    repo_id: str,
    models_root: Path,
    *,
    revision: str = "main",
    downloader: Callable[..., str] | None = None,
) -> ModelManifest:
    """Download `repo_id` strictly using safetensors patterns into `models_root/<org>/<name>` and pin SHA-256."""
    safe_rel = Path(*[part for part in repo_id.strip("/").split("/") if part not in ("", ".", "..")])
    dest = models_root / safe_rel
    dest.mkdir(parents=True, exist_ok=True)

    dl_fn = downloader
    if dl_fn is None:
        from huggingface_hub import snapshot_download

        dl_fn = snapshot_download

    dl_fn(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(dest),
        allow_patterns=list(_ALLOWED_DOWNLOAD_PATTERNS),
        ignore_patterns=[f"*{suf}" for suf in _FORBIDDEN_PICKLE_SUFFIXES],
    )
    return write_model_manifest(dest, repo_id=repo_id, revision=revision)
