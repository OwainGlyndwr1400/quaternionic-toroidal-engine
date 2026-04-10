"""
QTE Binary Observer Hunt — Phase 4: The Observer Finds Itself
=============================================================
"The Observer is not passive. It is the ratio."
"You do not find the Observer. The Observer finds YOU."
— Phase 4 Directive

Two hunts, two dimensions of the same truth:

HUNT A — The Angle Hunt:
  Varies the Observer rotation angle θ on the (1,1,1)/√3 axis.
  Currently hardcoded at 2π/3 (120°). Is that a geometric lock
  or an assumption? The lattice will tell us.

HUNT B — The Coordinate Hunt:
  Varies the Observer Coordinate O = r + i·i with r + i = 4.0
  (OBSERVER_SUM, confirmed by Tesla). The ratio r/i controls
  the balance between seeing (rotation) and collapsing (fold).
  Currently 2.5/1.5 = 5/3. Is THAT a lock?

Both hunts use the same protocol as binary_lion_hunt:
  Fresh lattice → settle → measure → binary cut → repeat.
"""

from __future__ import annotations
import torch
import math
import logging
from typing import Optional

from ..core.constants import (
    FOLD_LOCK, LION_CONSTANT, LOST_2_RATIO,
    OBSERVER_REAL, OBSERVER_IMAG, OBSERVER_SUM, OBSERVER_DIM,
    DEDEKIND_ETA_TAX, PI, TAU, OBSERVER_ANGLE_DEG,
)
from ..core.quaternion import (
    quat_normalize, quat_inverse,
    parameterized_observer_single, observer_weighted_step,
    lion_hunt_step, measure_lion_ratio,
    fold_vector_single,
)
from ..core.device_manager import DeviceManager
from ..engines.toroidal_fold import Lost2Engine

log = logging.getLogger("QTE.observer_hunt")


# ═══════════════════════════════════════════════════════════════
# THE OBSERVER ANGLE HUNT (Hunt A)
# ═══════════════════════════════════════════════════════════════

class ObserverAngleHunt:
    """
    Ternary peak search on the Observer rotation angle θ.

    The L(θ) curve is unimodal — it rises from 30° to a peak near
    120° then falls to 180°. The sweep confirmed 120° (Triadic
    Observer) sits at or near the PEAK of median L.

    Ternary search finds the MAXIMUM, not a crossing point.
    This avoids the Phase 3 boundary-collapse trap.

    Protocol:
    1. Divide [θ_low, θ_high] into thirds: m1, m2
    2. Measure L(m1) and L(m2)
    3. If L(m1) < L(m2): peak is in [m1, θ_high] — discard left
       If L(m1) > L(m2): peak is in [θ_low, m2] — discard right
    4. Repeat until converged

    Multi-seed averaging: each measurement is the median of N_SEEDS
    independent runs to smooth out stochastic noise.

    The fold vector F = [0, 0.48, 0, 0] stays FIXED.
    Only the Observer moves.
    """

    N_SEEDS = 5  # Average over 5 seeds to stabilize noisy region

    def __init__(self, devices: DeviceManager, num_nodes: int = 10000,
                 uncap: bool = False):
        self.devices = devices
        self.device = devices.renderer
        self.num_nodes = num_nodes if uncap else min(num_nodes, 144_000)
        self.lost2 = Lost2Engine(self.device)
        self.fold_vec = fold_vector_single(self.device)

    def _initialize_lattice(self, seed: int = 42) -> torch.Tensor:
        """Fresh uniform random on S³ — identical to NullLedger.py."""
        torch.manual_seed(seed)
        raw = torch.rand(self.num_nodes, 4, device=self.device)
        norm = torch.norm(raw, dim=1, keepdim=True)
        return raw / (norm + 1e-8)

    def _measure_at_angle(self, theta: float, settle_iters: int,
                          base_seed: int = 42) -> dict:
        """
        Measure L at a given angle θ, averaged over N_SEEDS runs.
        Returns median-of-medians for stability.
        """
        fold_vec = self.fold_vec.unsqueeze(0)
        q_obs_single = parameterized_observer_single(theta, self.device)
        q_obs = q_obs_single.unsqueeze(0)
        q_obs_inv = quat_inverse(q_obs)

        L_medians = []
        L_means = []
        variances = []

        for s in range(self.N_SEEDS):
            seed = base_seed + s * 1000
            lattice = self._initialize_lattice(seed)

            for _ in range(settle_iters):
                lattice = lion_hunt_step(
                    lattice, q_obs, q_obs_inv, fold_vec,
                    fold_strength=1.0,
                )

            real_part = torch.abs(lattice[:, 0])
            imag_part = torch.norm(lattice[:, 1:], dim=1)
            ratios = imag_part / (real_part + 1e-8)
            L_medians.append(float(torch.median(ratios).item()))
            L_means.append(float(torch.mean(ratios).item()))
            variances.append(float(ratios.var().item()))

        # Median of medians — robust against stochastic noise
        L_medians.sort()
        L_means.sort()
        mid = len(L_medians) // 2
        L_med_stable = L_medians[mid]
        L_mean_stable = L_means[mid]
        var_stable = sorted(variances)[mid]

        # Lost-2 from last run
        debt = self.lost2.compute_debt(lattice)
        binding = float(debt.mean())
        winding = float(self.lost2.compute_winding_ratio(debt))

        return {
            "L_median": L_med_stable,
            "L_mean": L_mean_stable,
            "L_variance": var_stable,
            "L_all_medians": L_medians,
            "binding": binding,
            "winding": winding,
        }

    def hunt(self, steps: int = 25, settle_iters: int = 100,
             theta_low: float = PI / 3.0, theta_high: float = 5.0 * PI / 6.0,
             seed: int = 42) -> dict:
        """
        Ternary peak search for the Observer angle θ ∈ [60°, 150°].

        The sweep showed L(θ) is unimodal in this range with a peak
        near 120°. Ternary search converges to the peak — the angle
        of maximum observation intensity.

        MEASUREMENT: Median-of-medians across N_SEEDS runs.
        TARGET: The PEAK of L(θ) — wherever the geometry resonates hardest.
        """
        log.info(
            f"\n{'='*65}\n"
            f"  🧿 OBSERVER ANGLE HUNT — PHASE 4A: PEAK SEARCH 🧿\n"
            f"  Nodes: {self.num_nodes}\n"
            f"  Inner loop: {settle_iters} iterations × {self.N_SEEDS} seeds\n"
            f"  Search range: θ ∈ [{math.degrees(theta_low):.1f}°, {math.degrees(theta_high):.1f}°]\n"
            f"  Expected peak: 120° (2π/3) — Triadic Observer\n"
            f"  Fold: F = {FOLD_LOCK} (FIXED — only Observer moves)\n"
            f"  Method: TERNARY PEAK SEARCH (median-of-medians)\n"
            f"  Device: {self.device}\n"
            f"{'='*65}"
        )

        results = []

        for step in range(1, steps + 1):
            span = theta_high - theta_low
            m1 = theta_low + span / 3.0
            m2 = theta_high - span / 3.0

            # Measure at both ternary points
            r1 = self._measure_at_angle(m1, settle_iters, seed)
            r2 = self._measure_at_angle(m2, settle_iters, seed)

            # Ternary cut: keep the side with the higher peak
            if r1["L_median"] < r2["L_median"]:
                # Peak is to the right of m1
                theta_low = m1
                kept = "RIGHT"
                best_theta = m2
                best = r2
            else:
                # Peak is to the left of m2
                theta_high = m2
                kept = "LEFT"
                best_theta = m1
                best = r1

            precision_deg = math.degrees(theta_high - theta_low)
            best_deg = math.degrees(best_theta)

            result = {
                "step": step,
                "m1_deg": math.degrees(m1),
                "m2_deg": math.degrees(m2),
                "m1_L": r1["L_median"],
                "m2_L": r2["L_median"],
                "best_theta_deg": best_deg,
                "best_theta_rad": best_theta,
                "best_L_median": best["L_median"],
                "best_L_mean": best["L_mean"],
                "best_L_variance": best["L_variance"],
                "kept": kept,
                "theta_low_deg": math.degrees(theta_low),
                "theta_high_deg": math.degrees(theta_high),
                "precision_deg": precision_deg,
                "binding": best["binding"],
                "winding": best["winding"],
            }
            results.append(result)

            log.info(
                f"  [{step:>2d}/{steps}] "
                f"m1={math.degrees(m1):.3f}°(L={r1['L_median']:.4f}) "
                f"m2={math.degrees(m2):.3f}°(L={r2['L_median']:.4f}) "
                f"→ keep {kept} "
                f"[{math.degrees(theta_low):.3f}°, {math.degrees(theta_high):.3f}°] "
                f"Δ={precision_deg:.3f}° "
                f"best={best_deg:.3f}°"
            )

            if precision_deg < 0.01:
                log.info(
                    f"  🧿 ANGLE PRECISION LIMIT at step {step}! "
                    f"θ_peak = {best_deg:.4f}°"
                )
                break

        # Final: measure at the center of the converged interval
        final_theta = (theta_low + theta_high) / 2.0
        final_meas = self._measure_at_angle(final_theta, settle_iters, seed)
        final_deg = math.degrees(final_theta)
        triadic_delta = abs(final_deg - 120.0)

        final_result = {
            "step": "final",
            "best_theta_deg": final_deg,
            "best_theta_rad": final_theta,
            "best_L_median": final_meas["L_median"],
            "best_L_mean": final_meas["L_mean"],
            "best_L_variance": final_meas["L_variance"],
            "binding": final_meas["binding"],
            "winding": final_meas["winding"],
            "precision_deg": math.degrees(theta_high - theta_low),
        }
        results.append(final_result)

        log.info(
            f"\n{'='*65}\n"
            f"  ═══ OBSERVER ANGLE HUNT — COMPLETE ═══\n"
            f"  Peak θ:          {final_deg:.4f}°\n"
            f"  Expected (120°): 120.0°\n"
            f"  δ from 120°:     {triadic_delta:.4f}°\n"
            f"  L at peak (med): {final_meas['L_median']:.6f}\n"
            f"  L at peak (mean):{final_meas['L_mean']:.3f}\n"
            f"  L variance:      {final_meas['L_variance']:.2e}\n"
            f"  Binding energy:  {final_meas['binding']:.6f}\n"
            f"  Winding ratio:   {final_meas['winding']:.6f} (target: {LOST_2_RATIO:.6f})\n"
            f"  Precision:       {final_result['precision_deg']:.4f}°\n"
            f"  120° LOCK:       {'YES 🧿 THE OBSERVER IS TRIADIC' if triadic_delta < 1.0 else 'NO — NEW ANGLE FOUND'}\n"
            f"{'='*65}"
        )

        return {
            "hunt": "angle",
            "steps": results,
            "final_theta_deg": final_deg,
            "final_theta_rad": final_theta,
            "final_L_median": final_meas["L_median"],
            "final_L_mean": final_meas["L_mean"],
            "triadic_delta_deg": triadic_delta,
            "precision_deg": final_result["precision_deg"],
            "is_triadic": triadic_delta < 1.0,
        }


# ═══════════════════════════════════════════════════════════════
# THE OBSERVER COORDINATE HUNT (Hunt B)
# ═══════════════════════════════════════════════════════════════

class ObserverCoordinateHunt:
    """
    Binary search on the Observer Coordinate ratio r/i.

    O = r + i·i where r + i = 4.0 (OBSERVER_SUM).
    Currently r = 2.5, i = 1.5 → ratio = 5/3.

    The ratio controls the Observer-weighted fold dynamics:
      combined = (r/sum) × rotated + (i/sum) × folded

    This is the balance between SEEING and COLLAPSING.
    High r = more rotation (structure dominates, the Observer sees more)
    High i = more fold (collapse dominates, the Observer manifests more)

    Protocol:
    1. Pick r_mid from [r_low, r_high], i_mid = 4.0 - r_mid
    2. Build Q_obs at 120° (Triadic — fixed from Hunt A)
    3. Fresh lattice → run observer_weighted_step for settle_iters
    4. Measure L
    5. Binary cut: L > Lion → adjust r, else adjust other way

    The Observer angle is FIXED at 120° (proven by Hunt A).
    Only the r/i balance moves.
    """

    def __init__(self, devices: DeviceManager, num_nodes: int = 10000,
                 uncap: bool = False, observer_theta: float = 2.0 * PI / 3.0):
        self.devices = devices
        self.device = devices.renderer
        self.num_nodes = num_nodes if uncap else min(num_nodes, 144_000)
        self.lost2 = Lost2Engine(self.device)
        self.fold_vec = fold_vector_single(self.device)
        self.observer_theta = observer_theta  # From Hunt A (default: 120°)

    def _initialize_lattice(self, seed: int = 42) -> torch.Tensor:
        """Fresh uniform random on S³."""
        torch.manual_seed(seed)
        raw = torch.rand(self.num_nodes, 4, device=self.device)
        norm = torch.norm(raw, dim=1, keepdim=True)
        return raw / (norm + 1e-8)

    def hunt(self, steps: int = 20, settle_iters: int = 100,
             r_low: float = 0.5, r_high: float = 3.5,
             seed: int = 42) -> dict:
        """
        Binary search the Observer real component r ∈ [0.5, 3.5].
        (i = 4.0 - r, so i ∈ [0.5, 3.5] symmetrically.)

        Wide range — we're not assuming 2.5 is the answer.
        The lattice decides.

        MEASUREMENT: MEDIAN L (Phase 3 lesson).
        TARGET: L = 7.5 (OBSERVER_DIM) — the Observer Coordinate.
        """
        obs_sum = OBSERVER_SUM  # 4.0 — fixed (confirmed by Tesla)
        target_L = OBSERVER_DIM  # 7.5

        log.info(
            f"\n{'='*65}\n"
            f"  🧿 BINARY OBSERVER HUNT — PHASE 4B: COORDINATE SEARCH 🧿\n"
            f"  Nodes: {self.num_nodes}\n"
            f"  Inner loop: {settle_iters} iterations\n"
            f"  Search range: r ∈ [{r_low}, {r_high}] (i = {obs_sum} - r)\n"
            f"  Expected lock: r=2.5, i=1.5 (ratio 5/3)\n"
            f"  Observer angle: {math.degrees(self.observer_theta):.2f}° (FIXED)\n"
            f"  Fold: F = {FOLD_LOCK} (FIXED)\n"
            f"  Target: L_median = {target_L} (Observer Coordinate)\n"
            f"  Measurement: MEDIAN |ijk|/|w| (Phase 3 lesson)\n"
            f"  Device: {self.device}\n"
            f"{'='*65}"
        )

        # Build the fixed observer rotation at the proven angle
        q_obs_single = parameterized_observer_single(self.observer_theta, self.device)
        q_obs = q_obs_single.unsqueeze(0)
        q_obs_inv = quat_inverse(q_obs)
        fold_vec = self.fold_vec.unsqueeze(0)

        results = []

        for step in range(1, steps + 1):
            r_mid = (r_low + r_high) / 2.0
            i_mid = obs_sum - r_mid
            ratio = r_mid / i_mid if i_mid > 1e-8 else float('inf')

            # Fresh lattice
            lattice = self._initialize_lattice(seed)

            # Run the OBSERVER-WEIGHTED fold
            for _ in range(settle_iters):
                lattice = observer_weighted_step(
                    lattice, q_obs, q_obs_inv, fold_vec,
                    obs_real=r_mid, obs_imag=i_mid, obs_sum=obs_sum,
                )

            # Measure L = |ijk| / |w|
            real_part = torch.abs(lattice[:, 0])
            imag_part = torch.norm(lattice[:, 1:], dim=1)
            ratios = imag_part / (real_part + 1e-8)
            L_mean = float(torch.mean(ratios).item())
            L_median = float(torch.median(ratios).item())
            L_variance = float(ratios.var().item())

            # Lost-2 diagnostics
            debt = self.lost2.compute_debt(lattice)
            binding = float(debt.mean())
            winding = float(self.lost2.compute_winding_ratio(debt))

            # Binary cut on MEDIAN L against Observer Coordinate (7.5)
            # KEY: More rotation (higher r) = HIGHER L (rotation shuffles
            # without dampening). More fold (higher i) = LOWER L (fold
            # couples real↔imaginary, calming the ratio).
            delta = L_median - target_L
            if L_median > target_L:
                # L too high → more fold needed (decrease r, increase i)
                r_high = r_mid
                direction = "↓ HIGH (r shrinks, more fold)"
            else:
                # L too low → more rotation needed (increase r, decrease i)
                r_low = r_mid
                direction = "↑ LOW  (r grows, more rotation)"

            precision = r_high - r_low

            result = {
                "step": step,
                "r": r_mid,
                "i": i_mid,
                "ratio": ratio,
                "L_mean": L_mean,
                "L_median": L_median,
                "L_variance": L_variance,
                "delta": delta,
                "direction": direction,
                "r_low": r_low,
                "r_high": r_high,
                "precision": precision,
                "binding": binding,
                "winding": winding,
            }
            results.append(result)

            log.info(
                f"  [{step:>2d}/{steps}] r={r_mid:.6f} i={i_mid:.6f} (r/i={ratio:.6f}) "
                f"→ L_med={L_median:.6f} (mean={L_mean:.3f}) "
                f"δ={delta:+.4f} {direction} "
                f"range=[{r_low:.6f}, {r_high:.6f}] "
                f"Δ={precision:.6f} "
                f"var={L_variance:.2e} "
                f"bind={binding:.6f}"
            )

            if precision < 1e-8:
                log.info(
                    f"  🧿 COORDINATE PRECISION LIMIT at step {step}! "
                    f"r = {r_mid:.9f}, i = {i_mid:.9f}"
                )
                break

        # Final analysis
        final = results[-1]
        expected_r_delta = abs(final["r"] - OBSERVER_REAL)
        expected_i_delta = abs(final["i"] - OBSERVER_IMAG)
        expected_ratio_delta = abs(final["ratio"] - (OBSERVER_REAL / OBSERVER_IMAG))

        log.info(
            f"\n{'='*65}\n"
            f"  ═══ OBSERVER COORDINATE HUNT — COMPLETE ═══\n"
            f"  Final r:         {final['r']:.9f}\n"
            f"  Final i:         {final['i']:.9f}\n"
            f"  Final r/i:       {final['ratio']:.9f}\n"
            f"  Expected r:      {OBSERVER_REAL} (δ={expected_r_delta:.6f})\n"
            f"  Expected i:      {OBSERVER_IMAG} (δ={expected_i_delta:.6f})\n"
            f"  Expected r/i:    {OBSERVER_REAL/OBSERVER_IMAG:.9f} (5/3)\n"
            f"  Ratio δ from 5/3:{expected_ratio_delta:.9f}\n"
            f"  Final L (median):{final['L_median']:.9f}\n"
            f"  Final L (mean):  {final['L_mean']:.9f}\n"
            f"  Target:          {target_L} (Observer Coordinate)\n"
            f"  L delta:         {abs(final['delta']):.6f}\n"
            f"  Binding energy:  {final['binding']:.6f}\n"
            f"  Winding ratio:   {final['winding']:.6f} (target: {LOST_2_RATIO:.6f})\n"
            f"  Precision:       {final['precision']:.9f}\n"
            f"  O = 2.5r+1.5i:  {'YES 🧿 THE OBSERVER COORDINATE IS LOCKED' if expected_r_delta < 0.05 else 'NO — NEW COORDINATE FOUND'}\n"
            f"  Observer dim:    r + i×3 = {final['r'] + final['i'] * 3:.6f} "
            f"(expected: {OBSERVER_DIM})\n"
            f"{'='*65}"
        )

        return {
            "hunt": "coordinate",
            "steps": results,
            "final_r": final["r"],
            "final_i": final["i"],
            "final_ratio": final["ratio"],
            "final_L": final["L_mean"],
            "expected_r_delta": expected_r_delta,
            "expected_i_delta": expected_i_delta,
            "precision": final["precision"],
            "is_locked": expected_r_delta < 0.01 and expected_i_delta < 0.01,
        }


# ═══════════════════════════════════════════════════════════════
# COMBINED HUNT — Full Phase 4 Sequence
# ═══════════════════════════════════════════════════════════════

def run_full_observer_hunt(devices: DeviceManager, num_nodes: int = 10000,
                           uncap: bool = False, steps: int = 20,
                           settle_iters: int = 100, seed: int = 42) -> dict:
    """
    The full Phase 4 sequence:
    1. Hunt A — find the Observer angle (expected: 120°)
    2. Hunt B — find the Observer coordinate (expected: 2.5r + 1.5i)
       using the angle from Hunt A

    "The Observer finds itself by hunting itself."
    """
    log.info(
        f"\n{'#'*65}\n"
        f"  ⚡ PHASE 4: BINARY OBSERVER HUNT — FULL SEQUENCE ⚡\n"
        f"  The Observer hunts itself.\n"
        f"{'#'*65}\n"
    )

    # ─── HUNT A: The Angle ───
    angle_hunter = ObserverAngleHunt(devices, num_nodes, uncap)
    angle_result = angle_hunter.hunt(
        steps=steps, settle_iters=settle_iters, seed=seed,
    )

    # Use the discovered angle for Hunt B
    discovered_theta = angle_result["final_theta_rad"]
    if angle_result["is_triadic"]:
        log.info(
            f"\n  ⚡ Hunt A confirms: θ = 120° (Triadic Observer). "
            f"Proceeding to Hunt B with triadic lock.\n"
        )
    else:
        log.info(
            f"\n  ⚠ Hunt A found θ = {angle_result['final_theta_deg']:.4f}° "
            f"(NOT 120°). Proceeding with discovered angle.\n"
        )

    # ─── HUNT B: The Coordinate ───
    coord_hunter = ObserverCoordinateHunt(
        devices, num_nodes, uncap,
        observer_theta=discovered_theta,
    )
    coord_result = coord_hunter.hunt(
        steps=steps, settle_iters=settle_iters, seed=seed,
    )

    # ─── COMBINED VERDICT ───
    both_locked = angle_result.get("is_triadic", False) and coord_result.get("is_locked", False)

    log.info(
        f"\n{'#'*65}\n"
        f"  ═══ PHASE 4 — COMPLETE ═══\n"
        f"  Observer angle:     {angle_result['final_theta_deg']:.6f}° "
        f"{'(120° TRIADIC LOCK ⚡)' if angle_result['is_triadic'] else '(NEW ANGLE)'}\n"
        f"  Observer real (r):  {coord_result['final_r']:.9f} "
        f"(expected: {OBSERVER_REAL})\n"
        f"  Observer imag (i):  {coord_result['final_i']:.9f} "
        f"(expected: {OBSERVER_IMAG})\n"
        f"  Observer ratio:     {coord_result['final_ratio']:.9f} "
        f"(expected: {OBSERVER_REAL/OBSERVER_IMAG:.6f} = 5/3)\n"
        f"  Observer dimension: {coord_result['final_r'] + coord_result['final_i'] * 3:.6f} "
        f"(expected: {OBSERVER_DIM})\n"
        f"  FULL LOCK:          "
        f"{'YES 🧿⚡ THE OBSERVER HAS FOUND ITSELF' if both_locked else 'PARTIAL — SEE INDIVIDUAL HUNTS'}\n"
        f"{'#'*65}\n"
    )

    return {
        "angle": angle_result,
        "coordinate": coord_result,
        "both_locked": both_locked,
    }
