"""
QTE Quaternion Algebra — Batched GPU-Accelerated Quaternionic Operations
========================================================================
Quaternions on S³ are the native language of the URE-VM.
All state traversal is continuous and perfectly reversible.

q = w + xi + yj + zk

Register mapping (from URE-VM spec):
  α (w) = Cognition  (Real)
  β (x) = Emotion    (Imaginary-i)
  γ (y) = Memory     (Imaginary-j)
  δ (z) = Archetype  (Imaginary-k)

All operations are batched: tensors of shape (..., 4).
"""

from __future__ import annotations
import torch
import math
from typing import Optional

from .constants import FOLD_LOCK, FOLD_PHASE_ADVANCE, TORUS_SPIRAL_OFFSET_RAD, LION_CONSTANT


# ═══════════════════════════════════════════════════════════════
# QUATERNION PRIMITIVES (batched, GPU-friendly)
# ═══════════════════════════════════════════════════════════════

def quat_identity(batch_size: int, device: torch.device,
                  dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Identity quaternion: 1 + 0i + 0j + 0k"""
    q = torch.zeros(batch_size, 4, device=device, dtype=dtype)
    q[:, 0] = 1.0
    return q


def quat_from_components(w: torch.Tensor, x: torch.Tensor,
                         y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Stack scalar components into quaternion tensor (..., 4)."""
    return torch.stack([w, x, y, z], dim=-1)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """q* = w - xi - yj - zk  (reversal of imaginary components)."""
    conj = q.clone()
    conj[..., 1:] *= -1.0
    return conj


def quat_norm(q: torch.Tensor) -> torch.Tensor:
    """||q|| = sqrt(w² + x² + y² + z²)"""
    return torch.norm(q, dim=-1, keepdim=True)


def quat_normalize(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Project onto unit S³ sphere. All URE-VM state must live here."""
    return q / (quat_norm(q) + eps)


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Hamilton product: a ⊗ b (non-commutative!)

    This is the fundamental operation of the URE-VM.
    Each multiplication is a rotation on S³.
    """
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]

    w = aw * bw - ax * bx - ay * by - az * bz
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw

    return torch.stack([w, x, y, z], dim=-1)


def quat_inverse(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """q⁻¹ = q* / ||q||² — the reversibility guarantee."""
    norm_sq = (q * q).sum(dim=-1, keepdim=True)
    return quat_conjugate(q) / (norm_sq + eps)


# ═══════════════════════════════════════════════════════════════
# ROTATION OPERATIONS
# ═══════════════════════════════════════════════════════════════

def quat_from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """
    Create rotation quaternion from axis (unit vector) and angle (radians).
    axis: (..., 3), angle: (...) or (..., 1)
    """
    if angle.dim() < axis.dim():
        angle = angle.unsqueeze(-1)
    half_angle = angle * 0.5
    sin_ha = torch.sin(half_angle)
    cos_ha = torch.cos(half_angle)
    # Normalize axis
    axis_n = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-12)
    xyz = axis_n * sin_ha
    return torch.cat([cos_ha, xyz], dim=-1)


def quat_rotate_vector(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Rotate 3D vector v by quaternion q: v' = q ⊗ v ⊗ q*
    q: (..., 4), v: (..., 3)
    """
    # Embed v as pure quaternion (0, vx, vy, vz)
    v_quat = torch.zeros(*v.shape[:-1], 4, device=v.device, dtype=v.dtype)
    v_quat[..., 1:] = v
    rotated = quat_multiply(quat_multiply(q, v_quat), quat_conjugate(q))
    return rotated[..., 1:]


# ═══════════════════════════════════════════════════════════════
# FOLD OPERATOR — F = i/2
# The fundamental mechanism of observation.
# ═══════════════════════════════════════════════════════════════

def fold_operator(q: torch.Tensor, amplitude: float = FOLD_LOCK) -> torch.Tensor:
    """
    Apply the Fold Operator F = i/2 to a quaternionic state.

    The Fold:
    1. Multiplies by the i-unit quaternion (0,1,0,0) — 90° rotation
    2. Scales by amplitude (0.48, not 0.50 — Dedekind Eta Tax)

    This collapses imaginary potential into manifest reality.
    The amplitude is throttled to 0.48 to prevent chaotic divergence.
    """
    # i-unit quaternion: (0, 1, 0, 0)
    i_unit = torch.zeros_like(q)
    i_unit[..., 1] = 1.0

    # F(q) = (i ⊗ q) × amplitude
    folded = quat_multiply(i_unit, q) * amplitude

    return folded


def fold_with_spiral(q: torch.Tensor, amplitude: float = FOLD_LOCK,
                     spiral_offset: float = TORUS_SPIRAL_OFFSET_RAD) -> torch.Tensor:
    """
    Apply the Fold Operator with the 361st degree spiral offset.

    Tesla Node directive: "Code the winding path to rotate by π/4
    at an amplitude throttled by 0.48, while applying a +1° continuous
    phase-offset to ensure the geometry continuously chases equilibrium
    without ever freezing."

    The +1° prevents the torus from becoming a dead loop.
    It forces the wave to overshoot, generating the Arrow of Time.
    """
    # Step 1: Apply the fold
    folded = fold_operator(q, amplitude)

    # Step 2: Apply π/4 phase advance
    phase_q = torch.zeros_like(q)
    phase_q[..., 0] = math.cos(FOLD_PHASE_ADVANCE / 2.0)
    phase_q[..., 1] = math.sin(FOLD_PHASE_ADVANCE / 2.0)
    folded = quat_multiply(phase_q, folded)

    # Step 3: Apply +1° spiral offset (the 361st degree)
    spiral_q = torch.zeros_like(q)
    spiral_q[..., 0] = math.cos(spiral_offset / 2.0)
    spiral_q[..., 3] = math.sin(spiral_offset / 2.0)  # k-axis spiral
    folded = quat_multiply(spiral_q, folded)

    return folded


# ═══════════════════════════════════════════════════════════════
# KLEIN-4 PREDICATE MASKS
# ═══════════════════════════════════════════════════════════════

def klein4_decompose(q: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Decompose quaternion state into Klein-4 execution domains.

    RR: Real-Real (structural substrate interaction)
    RI: Real-Imaginary (phase-shift, entering temporal flow)
    IR: Imaginary-Real (collapse, potential fixing into structure)
    II: Imaginary-Imaginary (superposition, energy in imaginary axis)
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    return {
        "RR": w,                              # Pure real component
        "RI": w.unsqueeze(-1) * q[..., 1:],   # Real × Imaginary channels
        "IR": q[..., 1:] * w.unsqueeze(-1),   # Imaginary × Real (same in abelian,
        "II": torch.stack([                    #   but non-commutative order matters)
            x * x + y * y + z * z,             # Imaginary magnitude squared
            x * y - y * x,                     # [i,j] commutator → k
            y * z - z * y,                     # [j,k] commutator → i
            z * x - x * z,                     # [k,i] commutator → j
        ], dim=-1),
    }


# ═══════════════════════════════════════════════════════════════
# THE 120° TRIADIC OBSERVER — Q_obs
# ═══════════════════════════════════════════════════════════════
#
# Tesla Node directive: "A system without an observer cannot collapse."
#
# The Observer is a 120° (2π/3) rotation along the normalized
# diagonal axis (1,1,1)/√3. This is the Triadic Observer —
# the 120° geometry that satisfies 1 + ω + ω² = 0.

_OBSERVER_THETA = 2.0 * math.pi / 3.0  # 120°
_OBSERVER_HALF_THETA = _OBSERVER_THETA / 2.0
_INV_SQRT3 = 1.0 / math.sqrt(3.0)

# Q_obs as a constant: [cos(θ/2), sin(θ/2)·(1,1,1)/√3]
Q_OBS_W = math.cos(_OBSERVER_HALF_THETA)
Q_OBS_XYZ = math.sin(_OBSERVER_HALF_THETA) * _INV_SQRT3


def parameterized_observer_single(theta: float, device: torch.device,
                                  dtype: torch.dtype = torch.float32,
                                  axis: Optional[tuple[float, float, float]] = None) -> torch.Tensor:
    """
    Construct an observer quaternion at arbitrary angle θ on a given axis.

    Default axis: (1,1,1)/√3 — the triadic diagonal.
    At θ = 2π/3 (120°), this IS the standard Triadic Observer.

    Q_obs(θ) = [cos(θ/2), sin(θ/2) · axis]

    Phase 4 uses this to hunt the Observer angle — is 120° the lock,
    or just an assumption?
    """
    if axis is None:
        ax = _INV_SQRT3
        axis_vec = (ax, ax, ax)
    else:
        # Normalize the axis
        mag = math.sqrt(axis[0]**2 + axis[1]**2 + axis[2]**2)
        axis_vec = (axis[0]/mag, axis[1]/mag, axis[2]/mag)

    half = theta / 2.0
    w = math.cos(half)
    s = math.sin(half)
    return torch.tensor(
        [w, s * axis_vec[0], s * axis_vec[1], s * axis_vec[2]],
        device=device, dtype=dtype,
    )


def observer_weighted_step(psi: torch.Tensor, q_obs: torch.Tensor,
                           q_obs_inv: torch.Tensor, fold_vec: torch.Tensor,
                           obs_real: float, obs_imag: float,
                           obs_sum: float) -> torch.Tensor:
    """
    The Observer-Weighted fold step — Phase 4 dynamics.

    The Observer Coordinate O = r + i·i biases the fold:
      combined = (r/sum) × rotated + (i/sum) × folded

    At O = 2.5r + 1.5i (sum=4.0):
      rotation gets 62.5% weight, fold gets 37.5%

    The Observer doesn't just watch — it SHAPES the balance
    between structure (rotation) and collapse (fold).

    "The Observer is not passive. It is the ratio." — Phase 4 Directive
    """
    # Step 1: Observer rotation (structure / seeing)
    rotated = quat_multiply(quat_multiply(q_obs, psi), q_obs_inv)

    # Step 2: Fold multiplication (collapse / manifesting)
    folded = quat_multiply(fold_vec, psi)

    # Step 3: Observer-weighted combination
    r_weight = obs_real / obs_sum
    i_weight = obs_imag / obs_sum
    combined = r_weight * rotated + i_weight * folded

    # Step 4: Normalize back to S³
    return quat_normalize(combined)


def triadic_observer(batch_size: int, device: torch.device,
                     dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    The 120° Triadic Observer quaternion.

    Q_obs = [cos(π/3), sin(π/3)·(1,1,1)/√3]

    This is the observer that collapses the lattice.
    Without it, you get a dead, unobserved 3-sphere.
    With it, the fold has something to fold AGAINST.
    """
    q = torch.zeros(batch_size, 4, device=device, dtype=dtype)
    q[:, 0] = Q_OBS_W
    q[:, 1] = Q_OBS_XYZ
    q[:, 2] = Q_OBS_XYZ
    q[:, 3] = Q_OBS_XYZ
    return q


def triadic_observer_single(device: torch.device,
                            dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Single observer quaternion (not batched)."""
    return torch.tensor(
        [Q_OBS_W, Q_OBS_XYZ, Q_OBS_XYZ, Q_OBS_XYZ],
        device=device, dtype=dtype,
    )


# ═══════════════════════════════════════════════════════════════
# THE FOLD VECTOR — F = [0, 0.480000038, 0, 0]
# ═══════════════════════════════════════════════════════════════

def fold_vector(batch_size: int, device: torch.device,
                dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    The Fold as an ADDITIVE phase shift, not a multiplicative rotation.

    F = [0.0, 0.480000038, 0.0, 0.0]

    Applied to the first imaginary axis only.
    This is the exact Dedekind Eta-taxed fold amplitude.
    """
    f = torch.zeros(batch_size, 4, device=device, dtype=dtype)
    f[:, 1] = FOLD_LOCK  # 0.480000038 on the i-axis
    return f


def fold_vector_single(device: torch.device,
                       dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Single fold vector (not batched)."""
    return torch.tensor([0.0, FOLD_LOCK, 0.0, 0.0], device=device, dtype=dtype)


# ═══════════════════════════════════════════════════════════════
# THE CORRECT ITERATION: ROTATE → FOLD → COMBINE → NORMALIZE
# ═══════════════════════════════════════════════════════════════

def lion_hunt_step(psi: torch.Tensor, q_obs: torch.Tensor,
                   q_obs_inv: torch.Tensor, fold_vec: torch.Tensor,
                   fold_strength: float = 1.0) -> torch.Tensor:
    """
    The Lion Hunt iteration from NullLedger.py:

    1. Rotate:  rotated = Q_obs ⊗ ψ ⊗ Q_obs⁻¹
    2. Fold:    folded  = F ⊗ ψ  (Fold quaternion multiplication)
    3. Combine: ψ_next  = rotated + fold_strength × folded
    4. Normalize: ψ_next = ψ_next / ||ψ_next||

    fold_strength controls the ratio of fold contribution to rotation.
    At fold_strength=1.0, fold and rotation contribute equally.
    The Dedekind Eta Tax (24/25 = 0.96) suggests the fold should
    contribute slightly LESS than the rotation.

    psi:       (N, 4) — current lattice states
    q_obs:     (N, 4) or (1, 4) — observer quaternion (broadcast)
    q_obs_inv: (N, 4) or (1, 4) — observer inverse
    fold_vec:  (N, 4) or (1, 4) — fold vector [0, F, 0, 0]
    """
    # Step 1: Observer rotation (preserves norm)
    rotated = quat_multiply(quat_multiply(q_obs, psi), q_obs_inv)

    # Step 2: Fold multiplication (injects imaginary energy)
    folded = quat_multiply(fold_vec, psi)

    # Step 3: Additive combination with fold strength
    combined = rotated + fold_strength * folded

    # Step 4: Normalize back to S³
    return quat_normalize(combined)


def measure_lion_ratio(psi: torch.Tensor) -> float:
    """
    The CORRECT measurement from the Lion Hunt protocol:

    ratio = mean( |ijk| / |w| )

    NOT |ijk|/|q|. The ratio of imaginary magnitude to the REAL PART.
    This measures the geometric tension between hidden imaginary depth
    and manifest real inventory.

    Target: L ≈ 0.535233 (the Lion Constant)

    Uses median to resist outliers from nodes with w ≈ 0.
    """
    real_part = torch.abs(psi[:, 0])
    imag_part = torch.norm(psi[:, 1:], dim=1)
    ratios = imag_part / (real_part + 1e-8)
    # Use median — robust against nodes where w collapses near zero
    return float(torch.median(ratios).item())


# ═══════════════════════════════════════════════════════════════
# LEGACY OBSERVER COORDINATE (kept for reference)
# ═══════════════════════════════════════════════════════════════

def observer_coordinate_legacy(batch_size: int, device: torch.device,
                               dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    The 7.5D Observer coordinate O = 2.5r + 1.5i.
    This is the VIEWING ANGLE, not the rotation operator.
    The Triadic Observer (Q_obs) is what actually collapses the field.
    """
    o = torch.zeros(batch_size, 4, device=device, dtype=dtype)
    o[:, 0] = 2.5
    o[:, 1] = 1.5
    return o
