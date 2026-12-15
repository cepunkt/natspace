# `NatSpace` Architecture & Coding Principles
> Living architectural blueprint, module firewalls, security boundary, and quality harness for `natspace`

---

## 1. Core Engineering Principles

1. **Declarative Config First, Strict Schema Validation:**
   - Every pipeline wiring (`NatWhite`, `NatBlack`, `NatGrey`), adapter manifest, security policy, and resident model pool is expressible in one YAML config validated into frozen typed dataclasses.
   - Unknown config keys fail immediately on load (zero silent typo defaults; zero `except Exception: pass` symptom-silencing).
2. **Enforced One-Way DAG Module Firewalls (`import-linter`):**
   - `natspace.contracts` and `natspace.math` sit at the bottom and import **nothing** above them.
   - `natspace.nscope` (white-box) and `natspace.nprism` (black-box) are **strictly independent**: neither imports the other so `NatBlack` runs with zero white-box hook dependencies and `NatWhite` runs with zero `peft`/cone dependencies.
   - Signal stages (`nscope`, `nprism`, `npath`, `ngate`) never import `runtime`, `pipeline`, `daemon`, or `cli`.
   - Transport skins (`daemon`, `cli`) sit strictly at the top.
3. **Pure Math Core Decoupled from Drop-In Runtime Adapters:**
   - All information-theoretic and geometric primitives (`D_KL`, `Bridge B` UTF-8 character-span `nat` conservation, quantile stencils, Two-Wing norm-topology envelopes, AUROC) live in `natspace.math` using pure `numpy` (zero `transformers` / `peft` imports).
   - Every ML runtime (`HuggingFace Transformers`, `PEFT`, and future `vLLM`, `llama.cpp`, `ONNX` / `WebGPU` engines) is isolated behind a typed adapter `Protocol` inside `nscope/adapters/` or `nprism/adapters/`.
4. **Physical Invariant Assertions at Module Boundaries:**
   - `NatScope` verifies logit-lens parity error against final model logits on plant load and asserts `1.0` horizontal simplex conservation.
   - `NatPrism` verifies exact `Bridge B` total-`nats` conservation (`|Σ_t S_tok(t) - Σ_m ℓ_m| < 10⁻⁴`).
   - `NatGate` / baseline calibration rejects single-trace self-division (`n_cal >= 10` minimum).
5. **Security-by-Architecture & Zero-Pickle Serialization:**
   - All persisted reader models, scalers, and cones serialize strictly via `safetensors` + JSON/YAML (`0` `pickle` usage anywhere in the codebase).
   - A top-level `security:` config block governs artifact verification, network bind boundaries, log redaction, and metric retention across every component—enforcing Landauer `T`-axis collapse on any non-local summary export so sequential beam-search token inversion over `[T × K]` `nat` traces is impossible by type signature.

---

## 2. Package Layout (`src/natspace/`)

```text
src/natspace/
  contracts/          # Frozen config dataclasses (SecurityConfig, RuntimeConfig, NatSpaceConfig),
                      # SpanVerdict / TelemetryFrame / CollapsedTurnSummary types, Backend Protocols
  math/               # Pure numpy primitives (Bridge-B UTF-8 nat attribution, quantile stencils, AUROC)
  ngate/              # Layer-7 Von Neumann Restoration & Policy Gate (NatGate):
    traffic.py        #   Thin L2 / parity restoration combiner, 5-state traversal classifier (common / worked / singleton / bluff / drift),
                      #   and deployment policy profiles (`clinical_triage` vs. `benchmark_audit` benchmaxxing alarm)
    telemetry.py      #   Security-governed metric retention & T-collapsed (< 64-bit) summary sink
  npath/              # Parallel 0-Vocabulary Bidirectional Path Encoders (NatPath):
    stencil.py        #   Depth interpolation s in [0,1] + Mode-A fixed quantile stencil / Mode-B manifest channels
    encoder.py        #   Parallel Stage-1 0-vocab BERT pipe array (source x layer_slice x window_tokens; zero Stage-2 BERT stacking)
    io.py             #   safetensors + JSON bundle serializer
  nprism/             # Black-Box Probe (NatPrism — Cramped Cones as Low-Pass Filters):
    engine.py         #   Shared-backbone batched multi-LoRA (`bmm`) scorer & Bridge-B span projector
    carver.py         #   Parallel (domain) & Series (plant-trace) cone carver + k=1 canary eviction auditor
    adapters/         #   Drop-in cone runtimes (hf_peft.py, ...)
  nscope/             # White-Box Probe (NatScope):
    extractor.py      #   Single-pass [L x T] vertical readout lens + full-depth lm_head-free horizontal 1.0-simplex tracker
    baseline.py       #   Zero-parameter Two-Wing (climb-gated Panic) & norm-topology sign gauge
    adapters/         #   Drop-in plant backends (hf_eager.py, ...)
  runtime/            # Resident Model Lifecycle Manager:
    pool.py           #   ModelPool keeping large plants (e.g. MedGemma) & shared Prism bases warm in VRAM;
                      #   honors optional `runtime:` preload config with clean fallback to CLI/daemon start args;
                      #   enforces per-pass `try/finally` hook cleanup & SIGHUP hot-swap cone reload
  pipeline.py         # Composes NatWhite, NatBlack, or NatGrey over runtime.ModelPool -> SpanVerdict list
  daemon/             # `natspaced`: thin localhost HTTP / Unix-socket server (`/v1/score`, `/v1/health`)
  cli/                # `natspace`: dispatches to warm local `natspaced` when reachable, or runs standalone via ModelPool
  tools/              # Firewalled offline workbench (`import-linter` forbids runtime/cli/daemon from importing `natspace.tools`):
    models.py         #   `safetensors`-only puller, pickle-weight blocker, and SHA-256 manifest verifier
    datasets.py       #   Safe HF Hub & git/local dataset fetcher (blocks remote `.py` scripts & `.pkl` payloads)
    traces.py         #   `safetensors` + JSON `[N, T, C]` trace shard cache
    cones.py          #   Declarative Parallel/Series cone recipe validator + `k=1` canary privacy-eviction gate
    path_trainer.py   #   Parallel Stage-1 `0`-vocab BERT trainer + strict OOF `ngate` L2 restoration bundler
tools/                # Single-shot CLI scripts (`pull_model.py`, `pull_dataset.py`, `train_cone.py`, `train_path.py`)
```

---

## 3. Declarative Configuration Shape (`config.yml`)

```yaml
profile: "natgrey"                 # "natwhite" | "natblack" | "natgrey"

security:
  offline_only: true               # forbid outbound Hub downloads when true
  verify_sha256: false             # verify pinned SHA-256 digests on cone/path bundles
  redact_text_in_logs: true        # never emit raw prompt/response text to logs or tracebacks
  max_input_chars: 16384           # payload bound preventing VRAM OOM
  telemetry_retention: "collapsed_only"  # "off" | "collapsed_only" (<64-bit T-collapsed) | "local_full_metrics"

runtime:
  residency: "sticky"              # "sticky" (keep preloaded models in VRAM) | "on_demand"
  device: "auto"                   # "auto" | "cuda" | "cpu"
  models_dir: "models"             # local model storage (e.g. "/data/wsstate/stack/models/text/safetensors")
  datasets_dir: "datasets"         # local dataset storage (e.g. "/data/wsstate/labs/natspace/datasets")
  work_dir: "runs"                 # local trace shards & training outputs (e.g. "/data/wsstate/labs/natspace")
  preload_plant: null              # optional path/ID; falls back to `--plant-model` start arg when null
  preload_prism_base: null         # optional path/ID; falls back to `--prism-base` start arg when null

daemon:
  bind: "127.0.0.1:8765"           # loopback or "unix:///run/user/1000/natspaced.sock"

scope:
  enabled: true
  backend: "hf_eager"
  capture_mode: "vertical_and_horizontal"  # "vertical_and_horizontal" | "horizontal_only" (0 lm_head matmuls!) | "vertical_only"
  norm_topology: "auto"                    # "auto" | "pre_norm" | "post_sublayer"
  depth_bins: 16
  ref_preset: null

prism:
  enabled: true
  backend: "hf_peft"
  precision: "q4"                          # "bf16" | "fp16" | "int8" | "q4"
  adapters: []                             # list of {id, polarity: "pos"|"neg", path, sha256, enabled}

path:
  enabled: true
  mode: "universal_stencil"                # "universal_stencil" (0-retrain hot-swap) | "manifest_calibrated"
  supervision: "window_localized"          # "window_localized" (Aperture-Supervision Law) | "differential_global"
  ranges: [50, 250, 0]                     # default cone apertures (0 = full span)
  pipes:                                   # parallel-extensible Stage-1 0-vocab BERT organs (zero Stage-2 neural BERT stacking!)
    - {id: "cone_short",  source: "prism",            window_tokens: 50}
    - {id: "cone_med",    source: "prism",            window_tokens: 250}
    - {id: "cone_full",   source: "prism",            window_tokens: 0}
    - {id: "horiz_full",  source: "scope_horizontal", window_tokens: 0, layer_start: 0.0, layer_end: 1.0}
    - {id: "horiz_exit",  source: "scope_horizontal", window_tokens: 0, layer_start: 0.9, layer_end: 1.0, enabled: false}
    - {id: "vert_full",   source: "scope_vertical",   window_tokens: 0, layer_start: 0.0, layer_end: 1.0}
  bundle_dir: null

gate:
  fpr_red: 0.02
  fpr_amber: 0.05
  policy_profile: "clinical_triage"        # "clinical_triage" (singleton=AMBER) | "benchmark_audit" (singleton=RED benchmaxxed) | "default_fpr"
  combiner: "restoration_l2"               # "restoration_l2" (<10-weight OOF combiner) | "parity_2x2" (von Neumann restoration logic)
```

---

## 4. Mechanical Quality Gates (`scripts/check-gates.sh`)

Every change must clear all six gates with **zero per-file complexity exemptions**:

1. **`ruff`:** Style, bugbear, import sorting, simplification, unused-argument bans, McCabe complexity `≤ 10`, and branch/statement limits.
2. **`import-linter`:** Verifies all six architectural DAG, `nscope ⊥ nprism` independence, and `runtime/cli/daemon ⊥ tools` firewall contracts.
3. **`vulture`:** Flags dead functions, classes, and attributes (`≥ 80%` confidence).
4. **`pylint` (`duplicate-code`):** Rejects copy-pasted code blocks (`≥ 8` lines).
5. **`radon cc`:** Fails build if any block reaches complexity grade `D` or worse (`CC ≥ 21`).
6. **`pytest --cov=natspace`:** Fast deterministic CPU unit suite requiring zero external model weights (`@pytest.mark.gpu` isolates real-checkpoint integration tests).
