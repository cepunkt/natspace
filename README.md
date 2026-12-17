# NatSpace: Modular Signal Telemetry & Fault Detection in Nat Space
> Coordinate-free confabulation detection, differential reference cones, and `0`-vocabulary path readers for open-weight and closed-API language models—licensed under **Apache-2.0**.

Companion instrumentation package to [`cepunkt/mlpoking`](https://github.com/cepunkt/mlpoking) (`CC0-1.0` systems mechanics), [`cepunkt/mllabs`](https://github.com/cepunkt/mllabs) (`CC0-1.0` bench experiments), [`cepunkt/mlworkshop`](https://github.com/cepunkt/mlworkshop) (`CC0-1.0` open mechanism investigations), and [`cepunkt/mltripwire`](https://github.com/cepunkt/mltripwire) (`Apache-2.0` clinical benchmarks).

---

## Architecture Overview

`natspace` decomposes statistical sequence fault detection into four orthogonal components operating in **nats** (`-ln P`), wired via declarative YAML configurations without neuron coordinates or multi-sample polling:

1. **`NatScope` (`natspace.nscope` — White-Box Internal Probe):**
   Single-pass layerwise (`l = 0 .. L`) readout lens (`D_KL(P_l ‖ P_{l-1})`, `H(P_l)`), basis-free sublayer geometry (`cos(Δh_l, h_{l-1})`, norm-topology sign scaling across `Pre-Norm` vs. `Post-Sublayer RMSNorm`), and horizontal `1.0`-simplex concentration/sink evolution across depth.
2. **`NatPrism` (`natspace.nprism` — Black-Box Differential Reference Cones):**
   Refracts raw UTF-8 `(prompt, response)` text—including closed commercial APIs—across a bank of cramped (`< 150M`) single-job positive domain cones (*Parallel*) and negative bluff/chute cones (*Series*) via character-overlap-conserved `nats` (`Bridge B`), paired with `k = 1` canary privacy-eviction audits.
3. **`NatPath` (`natspace.npath` — `0`-Vocabulary Bidirectional Path Readers):**
   Compact `safetensors`-serialized bidirectional encoders reading completed coordinate-free `[T × C]` telemetry (`A ↔ B`) with **zero word embeddings**—supporting zero-retrain aggregate quantile stencils (`Mode A`), manifest-calibrated channels (`Mode B`), and multi-range span triangulation.
4. **`NatGate` (`natspace.ngate` — Layer-7 Calibration & Null Restoration):**
   Asymmetric false-alarm-calibrated traffic light (`OFF` / `AMBER` / `RED`), `2 × 2` (`Prism × Scope`) bluff-vs-rare-recall triage, deterministic Layer-7 registry hooks, and security-governed metric retention.

### Three Standard Profiles

| Profile | Active Signal Pipes | Target Deployment |
|---------|---------------------|-------------------|
| **`NatWhite`** | `NatScope → [NatPath] → NatGate` | Local open-weights models (`0` auxiliary reference models required) |
| **`NatBlack`** | `NatPrism → NatPath → NatGate` | Closed frontier APIs and web streams (`0` generator weight/logit access required) |
| **`NatGrey`** | `(NatScope ∥ NatPrism) → NatPath → NatGate` | High-stakes regulated open-weights stacks (bluff rejection + rare-specialist recall rescue) |

See [`docs/architecture.md`](docs/architecture.md) for module firewalls, resident model-pool lifecycle (`natspaced` vs. `natspace`), security configuration, and mechanical code-quality gates.

---

## Development & Quality Gates

```bash
pip install -e ".[dev]"
./scripts/check-gates.sh
```

---

## License

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)).

Mirrors: [`git.siglost.at/cepunkt/natspace`](https://git.siglost.at/cepunkt/natspace) · [`cgit.siglost.at/natspace.git`](https://cgit.siglost.at/natspace.git) · Contact: [`cepunkt@siglost.at`](mailto:cepunkt@siglost.at) · Security: [`SECURITY.md`](SECURITY.md)
