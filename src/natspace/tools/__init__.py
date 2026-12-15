# SPDX-License-Identifier: Apache-2.0
"""Offline workbench utilities (strictly firewalled from `natspace` runtime & `natspaced` daemon)."""

from natspace.tools.cones import (
    CanaryAuditReceipt,
    ConeTrainRecipe,
    audit_canary_eviction,
    load_cone_recipe,
    write_cone_receipt,
)
from natspace.tools.datasets import (
    DatasetManifest,
    assert_safe_dataset_files,
    pull_git_or_local_dataset,
    pull_hf_dataset,
    write_dataset_manifest,
)
from natspace.tools.models import (
    ModelManifest,
    assert_no_pickle_weights,
    pull_safetensors_model,
    verify_model_manifest,
    write_model_manifest,
)
from natspace.tools.path_trainer import (
    TrainedPathBundleReceipt,
    ZeroVocabPipeEncoder,
    train_parallel_path_bundle,
)
from natspace.tools.traces import TraceShard, load_trace_shard, save_trace_shard

__all__ = [
    "CanaryAuditReceipt",
    "ConeTrainRecipe",
    "DatasetManifest",
    "ModelManifest",
    "TraceShard",
    "TrainedPathBundleReceipt",
    "ZeroVocabPipeEncoder",
    "assert_no_pickle_weights",
    "assert_safe_dataset_files",
    "audit_canary_eviction",
    "load_cone_recipe",
    "load_trace_shard",
    "pull_git_or_local_dataset",
    "pull_hf_dataset",
    "pull_safetensors_model",
    "save_trace_shard",
    "train_parallel_path_bundle",
    "verify_model_manifest",
    "write_cone_receipt",
    "write_dataset_manifest",
    "write_model_manifest",
]
