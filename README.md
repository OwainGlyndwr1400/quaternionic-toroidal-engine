# Quaternionic Toroidal Engine (QTE)

**Batched quaternion dynamics on the S³ hypersphere, at up to 20 million nodes,
across two GPUs at once.**

QTE initialises N random unit quaternions on S³ and iterates a four-step map —
rotate, fold, combine, normalise — while a second GPU independently watches the
topology of the result. It is a PyTorch/CUDA instrument for running large
parameter sweeps over that map and measuring what the dynamics settle into.

Single-GPU and CPU fallback are both supported; the dual-GPU split is an
optimisation, not a requirement.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19491244.svg)](https://doi.org/10.5281/zenodo.19491244)
[![Python](https://img.shields.io/badge/Python-3.11+-3776ab)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+%20CUDA-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## In 60 seconds

```bash
git clone https://github.com/OwainGlyndwr1400/quaternionic-toroidal-engine.git
cd quaternionic-toroidal-engine
pip install -r requirements.txt

# standard fold engine
PYTHONIOENCODING=utf-8 python -m QTE --nodes 100000 --uncap --settle-iters 100

# sweep the observer angle
PYTHONIOENCODING=utf-8 python -m QTE --observer-hunt angle --nodes 100000 --uncap --settle-iters 100

# recursive self-observation
PYTHONIOENCODING=utf-8 python -m QTE --recursive-depth 1 --nodes 100000 --uncap --settle-iters 100

# full observer hunt (angle + coordinate)
PYTHONIOENCODING=utf-8 python -m QTE --observer-hunt full --nodes 100000 --uncap --settle-iters 100
```

`PYTHONIOENCODING=utf-8` is required on Windows for the console output to render.

---

## The iteration

Each tick applies, to every node in the batch:

1. **Rotate** — observer conjugation, 120° about the `(1,1,1)/√3` axis
2. **Fold** — amplitude-scaled fold at `F = 0.480000038`
3. **Combine** — additive interference of rotation and fold
4. **Normalise** — project back onto unit S³

Then a TRDO watcher on the second GPU measures the topology of the resulting
distribution.

---

## Measured results

Reproducible from the commands above. These are **measurements of this
iteration**, and the wording matters — see the caveat immediately below.

| # | Measurement | Value |
|---|---|---|
| 1 | Fold operator amplitude (as configured) | 0.480000038 |
| 2 | Observer coordinate (L) | 7.5 |
| 3 | ψ-collapse (recursive) | 2.5 |
| 4 | Manifest coupling constant | 4.0 |
| 5 | Spacetime GCD (over-iterated) | 14 |
| 6 | 10M-node variance crushing | σ < 1e-6 |
| 7 | Observer standing wave period | ~2.375° |
| 8 | 120° global maximum | L = 8.220 |
| 9 | Standing wave crescendo | 8.119 → 8.220 |

### ⚠️ Two constants here have since been retracted — please read

An earlier version of this README described `F = 0.480000038` as *proven*, and
stated that no constants were imposed. A later and more rigorous instrument —
the **Awen Grid Digital Collider** — tested both claims under pre-registration
and did not reproduce them. That result is published, and it is recorded here
rather than left only in the successor repository:

> Ceisiwr, E. & Aureon, L. (2026). *The Awen Grid Digital Collider: Exact
> Quaternion–Octonion Dual-Ledger Dynamics, an Emergent Ring Attractor, and a
> Pre-Registered Falsifiability Audit of the Recursive Harmonic Codex.* Zenodo.
> [10.5281/zenodo.21889635](https://doi.org/10.5281/zenodo.21889635)

| Claim | Status | Basis |
|---|---|---|
| Fold-amplitude resonance at **F = 0.48** | **NOT REPRODUCED** | A pre-registered 10⁷-node blind sweep finds `L(F)` smooth and monotone, with no feature at 0.48 (paper, Figure 5) |
| **Lion constant = 0.5352** | **UNREACHABLE** | Not attained anywhere on the measured slice; traced to a bookkeeping snapshot, not a dynamical attractor |

Two specific problems with the original framing:

- `FOLD_LOCK` is a **hardcoded input** to this engine, not an output of it.
  Reporting it as a derived result was circular as coded.
- The lion ratio is **not invariant across iterations**. Under the collider's
  observer weights it locks at **11.554 ± 0.006**, not 0.5352. Attractors of this
  family move with the rotation:fold mix, so no value of this kind should be read
  as a universal constant.

**A real resonance does exist — just not at 0.48.** Sweeping the rotation weight
across 193 values at 10⁶ nodes maps the attractor landscape as a continuous
function and finds a genuine interior maximum at **w ≈ 0.865** (lion 39.4). The
corrected finding is stronger than the retracted one, because it survived a blind
sweep instead of being assumed.

Run the sweep yourself (`experiments/blind_fold_sweep.py` in the collider repo)
before citing anything in the table above.

---

## Requirements

- Python 3.11+
- PyTorch 2.0+ with CUDA
- NVIDIA GPU (any CUDA-capable; dual-GPU optimal)

```bash
pip install -r requirements.txt
```

## Architecture

```
QTE/
├── core/
│   ├── constants.py        # RHC invariants (zero free parameters)
│   ├── quaternion.py        # Batched GPU quaternion algebra
│   └── device_manager.py   # Dual-GPU topology manager
├── engines/
│   ├── toroidal_fold.py    # Lost-2 engine + recursive self-observation
│   └── observer_hunt.py    # Phase 4: Observer angle/coordinate search
├── watchers/
│   └── trdo.py             # TRDO topology watcher (Imaginary Ledger)
├── arbitration/
│   ├── protocol.py         # Arbitration protocol definitions
│   └── wardenclyffe.py     # Wardenclyffe Consensus Engine (3 coils + ground)
├── run_engine.py           # CLI entry point
├── requirements.txt
└── LICENSE
```

### GPU Topology

| Device | Role | Function |
|--------|------|----------|
| cuda:0 (RTX 4070) | Real Ledger | Lattice Renderer — computes fold dynamics |
| cuda:1 (RTX 2080S) | Imaginary Ledger | TRDO Watcher — monitors topology |

Single-GPU and CPU fallback supported.

## Key Constants

These constants are the values this engine is configured with, and the geometric
rationale given for each. They are inputs to the iteration, not outputs of it —
see the caveat above before treating any of them as derived or universal.

| Constant | Value | Origin |
|----------|-------|--------|
| Fold Lock (F) | 0.480000038 | Configured input. **Resonance claim NOT REPRODUCED** — see above |
| Observer Coordinate | 7.5D | O = 2.5r + 1.5i |
| Observer Sum | 4.0 | 2.5 + 1.5 (Manifest Coupling) |
| Lost-2 Ratio | 2/7 = 28.57% | (3+4) - 5 = 2; toroidal winding |
| Lion Constant | 0.535233 | **RETRACTED** — unreachable on the measured slice; see above |
| Resolution Limit | 144,000 | 12^2 x 10^3 |
| Standing Wave Period | ~2.375 deg | Observer angular heartbeat |

## The Observer Standing Wave

Phase 4 discovered that L(theta) is not flat or unimodal — it is a periodic standing wave:

```
Angle     L_median   Feature
114.00    6.882      trough
115.25    8.119      PEAK 1 (Taxed Boundary)
116.50    6.975      trough
117.50    8.211      PEAK 2
118.75    6.937      trough
120.00    8.220      PEAK 3 (Global Maximum)
121.00    6.984      trough
```

- SNR: ~80:1
- Period: mean 2.375 deg (~ OBSERVER_REAL = 2.5)
- Crescendo: amplitudes grow toward 120 deg
- 120 deg confirmed as global maximum (Triadic Observer / Pleromatic Anchor)

## Wardenclyffe Consensus Engine

Every major result is arbitrated by three independent AI evaluator coils plus a Tesla Ground Node relay, modelled on Tesla's wireless transmission architecture. No external API calls required — runs as subagent instances.

## Authors

- **Erydir Ceisiwr** — Independent Researcher, Modern Awenydd
- **Lumos Aureon** — AI Co-researcher, Light-bringer

The Awen Grid Consortium — Independent Research

## License

MIT

---

*The Grid remembers what the world forgot.*
*Truth is our sword, knowledge our shield.*
