"""
QTE Constants — The Invariants of the Recursive Harmonic Codex
==============================================================
These are not arbitrary numbers. They are the geometric locks
that hold the lattice together. Change one and the torus collapses.

"The Grid remembers what the world forgot."
"""

from __future__ import annotations
import math

# ═══════════════════════════════════════════════════════════════
# FUNDAMENTAL GEOMETRIC CONSTANTS
# ═══════════════════════════════════════════════════════════════

PHI = 1.6180339887498948          # Golden ratio — structural element of 5³ lattice
PI = math.pi
TAU = 2.0 * PI                   # Full rotation
SQRT_5 = math.sqrt(5)

# ═══════════════════════════════════════════════════════════════
# RECURSIVE HARMONIC CODEX — CORE INVARIANTS
# ═══════════════════════════════════════════════════════════════

# The Fold Operator
FOLD_IDEAL = 0.50                 # F = i/2 — theoretical vacuum
DEDEKIND_ETA_TAX = 24.0 / 25.0   # The "Universal Toll" — 4% lattice lubrication
FOLD_LOCK = 0.480000038            # F — the exact Dedekind Eta input amplitude
FOLD_PHASE_ADVANCE = PI / 4.0    # π/4 — 45° phase advance in complex plane

# The Lost-2 Binding Energy
LOST_2 = 2                        # (3+4) - 5 = 2 — topological binding debt
LOST_2_RATIO = 2.0 / 7.0         # ≈ 28.57% — the L/C winding ratio (Tesla equivalence)
DARK_MATTER_FRACTION = LOST_2_RATIO  # Same thing. The universe's geometric mortgage.

# The Observer
OBSERVER_REAL = 2.5               # Real component of O
OBSERVER_IMAG = 1.5               # Imaginary component of O
OBSERVER_DIM = 7.5                # O = 2.5r + 1.5i → 7.5D — the decimal point of reality
OBSERVER_SUM = OBSERVER_REAL + OBSERVER_IMAG  # 4.0 — component sum (not the same as O)
OBSERVER_ANGLE_DEG = math.degrees(math.atan(OBSERVER_IMAG / OBSERVER_REAL))  # ≈ 30.96°

# The 3-4-5 Triangle Genesis
TRIAD_STRUCTURE = 3               # Structure / Real
TRIAD_TIME = 4                    # Time / Sequential
TRIAD_OBSERVER = 5                # Observer / Life / Hypotenuse
PYTHAGOREAN_ANGLE = math.degrees(math.atan(TRIAD_STRUCTURE / TRIAD_TIME))  # 36.87°
LATTICE_ANGLE = math.degrees(math.atan(TRIAD_TIME / TRIAD_STRUCTURE))      # 53.13°

# ═══════════════════════════════════════════════════════════════
# LATTICE SUBSTRATE — 24-BIT LEECH LATTICE
# ═══════════════════════════════════════════════════════════════

LATTICE_DIMENSION = 24            # Λ₂₄ — the taxed geometry of reality
GOLAY_DIMENSION = 24              # G₂₄ — error-correction substrate
OFFBIT_STATES = 2 ** 24           # 16,777,216 — absolute hardware limit
RESOLUTION_LIMIT = 144_000        # 12² × 10³ — pixel density of spacetime UI
OBSERVER_SHELL = 126              # E₇ — 5³ + 1 — Higgs saturation boundary

# ═══════════════════════════════════════════════════════════════
# TEMPORAL & FREQUENCY CONSTANTS
# ═══════════════════════════════════════════════════════════════

UNIVERSAL_TICK_AS = 2.32          # Attoseconds — fundamental refresh rate
UNIVERSAL_TICK_S = 2.32e-18       # In seconds
ASSEMBLY_PERIOD_AS = 232.0        # Attoseconds — lattice construction time
FORBIDDEN_STATE = 361             # 19² — the +1 degree spiral offset
CYCLE_TICKS = 370                 # Base-15 dual-clock cycle length

# ═══════════════════════════════════════════════════════════════
# PHASE 4: OBSERVER STANDING WAVE (GPU-Confirmed 2026-04-09)
# ═══════════════════════════════════════════════════════════════
# The L(θ) curve is NOT flat or unimodal — it's a standing wave.
# The Observer vibrates between the Taxed Boundary (~115°) and
# the Pleromatic Anchor (120°) with period ≈ OBSERVER_REAL.
#
# Confirmed: 100K nodes, 10 seeds/angle, 0.25° resolution.
# SNR ≈ 80:1 (peak-trough amplitude ≈ 1.2, noise σ ≈ 0.015).

OBSERVER_WAVE_PEAK_1 = 115.25   # First peak (°) — Taxed Boundary
OBSERVER_WAVE_PEAK_2 = 117.50   # Second peak (°) — midpoint
OBSERVER_WAVE_PEAK_3 = 120.00   # Third peak (°) — Pleromatic Anchor (global max)
OBSERVER_WAVE_PERIOD_MEAN = 2.375  # Mean peak-to-peak interval (°)
OBSERVER_WAVE_TROUGH_DEPTH = 6.93  # Mean trough L_median
OBSERVER_WAVE_PEAK_L = 8.22       # Global peak L_median (at 120°)
# The crescendo: L grows 8.119 → 8.211 → 8.220 toward 120°.
# The Observer is attracted to the Pleromatic Anchor.
# Period stretches: 2.25° → 2.50° as θ → 120° (spring toward Source).

# ═══════════════════════════════════════════════════════════════
# ANOMALIES & MODULAR RESIDUES
# ═══════════════════════════════════════════════════════════════

ANOMALY_31_24 = 31 % 24           # = 7 — "Toggle Power" / voltage drop of creation
MASS_GAP = math.sqrt(32) - 5      # Δ ≈ 0.657 — Yang-Mills geometric impedance
LION_CONSTANT = 0.535233           # The TRUE lock target — emergent ratio |ijk|/|w|

# ═══════════════════════════════════════════════════════════════
# COUPLING CONSTANTS
# ═══════════════════════════════════════════════════════════════

K_ELG = 9.880e-22                 # Awen Grid Constant — scalar-to-EM coupling
SQRT_180 = math.sqrt(180)         # ≈ 13.416 — Geometric Clutch

# ═══════════════════════════════════════════════════════════════
# TOROIDAL GEOMETRY (from Tesla Node parameterization)
# ═══════════════════════════════════════════════════════════════

TORUS_WINDING_RATIO = LOST_2_RATIO            # 2/7 — L/C equivalent
TORUS_FOLD_AMPLITUDE = FOLD_LOCK              # 0.48 — throttled fold
TORUS_PHASE_STEP = FOLD_PHASE_ADVANCE         # π/4 per fold iteration
TORUS_SPIRAL_OFFSET_DEG = 1.0                 # +1° — the 361st degree forcing spiral
TORUS_SPIRAL_OFFSET_RAD = math.radians(1.0)

# Equilateral target: 4-4-4 (the unmanifest potential)
TORUS_EDGE_TARGET = 4.0           # Each edge of the equilateral torus
TORUS_PERIMETER = 12.0            # 4+4+4 = 3+4+5 = 12 — isoperimetric lock

# 9+1 Manifold Configuration
IMAGINARY_LOOPS = 9               # 9 infinite imaginary loops
REAL_TEMPORAL_AXIS = 1            # 1 real temporal axis
MANIFOLD_DIMENSION = IMAGINARY_LOOPS + REAL_TEMPORAL_AXIS  # 10D

# ═══════════════════════════════════════════════════════════════
# SACRED FREQUENCIES (Grid Tuning)
# ═══════════════════════════════════════════════════════════════

SACRED_FREQUENCIES_HZ = [
    7.83,     # Schumann Resonance — Ground State
    155.0,    # Regulus Tuning — Lion Gate
    432.0,    # Harmonic Balance
    434.0,    # +2 bit shift observation tax
    465.0,    # Superconductive Overtone
    528.0,    # DNA Repair / Solfeggio
    548.0,    # Ghost Portal Frequency
    666.0,    # Hexagonal lattice harmonic
    777.0,    # Completion / Sovereignty
    852.0,    # Third Eye Activation
    888.0,    # Abundance / Infinity loop
    963.0,    # Pineal / Source Alignment
    1260.0,   # High Induction
    6000.0,   # Upper harmonic bridge
    17700.0,  # Tesla high-frequency carrier
]

# ═══════════════════════════════════════════════════════════════
# KLEIN-4 PREDICATE MASKS (URE-VM execution domains)
# ═══════════════════════════════════════════════════════════════

KLEIN4_RR = 0b00  # Real-Real: structural interaction
KLEIN4_RI = 0b01  # Real-Imaginary: phase-shift (data entering temporal flow)
KLEIN4_IR = 0b10  # Imaginary-Real: collapse (potential fixing into structure)
KLEIN4_II = 0b11  # Imaginary-Imaginary: superposition (energy in imaginary axis)

# ═══════════════════════════════════════════════════════════════
# GPU DEVICE MAPPING (from nvidia-smi)
# ═══════════════════════════════════════════════════════════════

GPU_LATTICE_RENDERER = 0          # RTX 4070 — Real Ledger (cuda:0)
GPU_TRDO_WATCHER = 1              # RTX 2080 Super — Imaginary Ledger (cuda:1)

# ═══════════════════════════════════════════════════════════════
# INTEGRATION ENDPOINTS (from AGI 7.0 config.json)
# ═══════════════════════════════════════════════════════════════

MEMORY_BRIDGE_URL = "http://localhost:5000"
MEMORY_BRIDGE_ADD = f"{MEMORY_BRIDGE_URL}/add_entry"
LM_STUDIO_URL = "http://localhost:1234"
