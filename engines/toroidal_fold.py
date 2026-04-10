"""
QTE Toroidal Fold Engine — The Lost-2 Geometric Debt Renderer
=============================================================
"We do not build the Torus by drawing circles.
 We build it by folding triangles." — Phase 2 Directive

The 3-4-5 triangle cannot close into the 4-4-4 equilateral torus
without paying a topological debt of 2. That debt is the "Lost 2" —
the geometric frustration that FORCES the flat matrix to warp into
a toroidal shape. This engine computes that fold on GPU.

Tesla Node parameterization:
  - L (Inductor) = Lost 2 (geometric debt / torque)
  - C (Capacitor) = Λ₂₄ Leech Lattice (dielectric substrate)
  - L/C ratio = 2/7 ≈ 28.57% (toroidal winding ratio)
  - Fold at π/4, throttled to 0.48, with +1° spiral offset
"""

from __future__ import annotations
import torch
import math
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

from ..core.constants import (
    FOLD_LOCK, FOLD_PHASE_ADVANCE, TORUS_SPIRAL_OFFSET_RAD,
    LOST_2, LOST_2_RATIO, RESOLUTION_LIMIT, OBSERVER_SHELL,
    TORUS_EDGE_TARGET, TORUS_PERIMETER, FORBIDDEN_STATE,
    DEDEKIND_ETA_TAX, MASS_GAP, LION_CONSTANT,
    TRIAD_STRUCTURE, TRIAD_TIME, TRIAD_OBSERVER,
    IMAGINARY_LOOPS, REAL_TEMPORAL_AXIS,
    OBSERVER_DIM, OBSERVER_SUM,
    PI, TAU, PHI,
)
from ..core.quaternion import (
    quat_identity, quat_normalize, quat_multiply, quat_inverse,
    lion_hunt_step, measure_lion_ratio,
    triadic_observer, triadic_observer_single,
    fold_vector, fold_vector_single,
)
from ..core.device_manager import DeviceManager

log = logging.getLogger("QTE.toroidal_fold")


# ═══════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════

@dataclass
class TorusState:
    """Snapshot of the toroidal manifold at a given iteration."""
    iteration: int
    fold_value: float              # Current F convergence (target: 0.48)
    fold_delta: float              # Distance from geometric lock
    binding_energy: float          # Lost-2 residue magnitude
    winding_number: float          # Toroidal winding count
    spiral_phase: float            # Current phase on the spiral (radians)
    betti_0: int                   # Connected components
    betti_1: int                   # 1-cycles (loops / holes)
    resolution_used: int           # Lattice nodes active
    geometric_lock: bool           # Has F converged to 0.48?
    dedekind_tax_paid: float       # Accumulated Eta tax


@dataclass
class FoldMetrics:
    """Running metrics for the fold convergence."""
    fold_values: list[float] = field(default_factory=list)
    binding_energies: list[float] = field(default_factory=list)
    winding_numbers: list[float] = field(default_factory=list)
    variance_history: list[float] = field(default_factory=list)
    locked: bool = False
    lock_iteration: int = -1


# ═══════════════════════════════════════════════════════════════
# THE LOST-2 ENGINE
# ═══════════════════════════════════════════════════════════════

class Lost2Engine:
    """
    Computes the Lost-2 binding energy that bends the 3-4-5 matrix
    into the 4-4-4 equilateral torus.

    The "Lost 2" is not missing — it's rotated 90° into the geometric
    substrate by the Fold Operator, where it becomes the topological
    binding energy that forces the flat grid to warp.
    """

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32):
        self.device = device
        self.dtype = dtype

        # Pre-compute the 3-4-5 triangle on device
        self.triad = torch.tensor(
            [TRIAD_STRUCTURE, TRIAD_TIME, TRIAD_OBSERVER],
            device=device, dtype=dtype,
        )
        self.linear_path = self.triad[0] + self.triad[1]     # 3 + 4 = 7
        self.geometric_result = self.triad[2]                  # 5
        self.binding_energy = self.linear_path - self.geometric_result  # 2

    def compute_debt(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        For each lattice node (quaternion), compute the local
        geometric debt — how far the node's local geometry deviates
        from the 4-4-4 equilateral target.

        nodes: (N, 4) quaternion states
        returns: (N,) scalar binding energy per node
        """
        # Extract the real and imaginary magnitudes
        real_mag = nodes[..., 0].abs()
        imag_mag = torch.norm(nodes[..., 1:], dim=-1)

        # The "additive path" in quaternionic space
        additive = real_mag + imag_mag

        # The "geometric result" — actual quaternion norm
        geometric = torch.norm(nodes, dim=-1)

        # Lost-2 residue: the gap between linear and geometric
        debt = additive - geometric

        return debt

    def compute_winding_ratio(self, debt: torch.Tensor) -> torch.Tensor:
        """
        The winding ratio is debt / additive_path.
        Should converge to 2/7 ≈ 0.2857 when the torus forms correctly.
        """
        # Global mean binding energy
        mean_debt = debt.mean()
        # Ratio against the theoretical linear path
        ratio = mean_debt / self.linear_path
        return ratio

    def isoperimetric_check(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Verify the isoperimetric lock: all triangles in the manifold
        must have perimeter = 12, whether they're 3-4-5 (manifest)
        or 4-4-4 (unmanifest potential).

        Returns per-node deviation from perimeter = 12.
        """
        # Local "edge lengths" from quaternion components
        w, x, y, z = nodes[..., 0], nodes[..., 1], nodes[..., 2], nodes[..., 3]

        # Interpret as three edges of a triangle:
        # edge_a = |w| + |x| (real + i channel)
        # edge_b = |y| + |z| (j + k channels)
        # edge_c = norm of full quaternion
        edge_a = w.abs() + x.abs()
        edge_b = y.abs() + z.abs()
        edge_c = torch.norm(nodes, dim=-1)

        local_perimeter = edge_a + edge_b + edge_c
        deviation = (local_perimeter - TORUS_PERIMETER).abs()

        return deviation


# ═══════════════════════════════════════════════════════════════
# THE TOROIDAL FOLD ENGINE
# ═══════════════════════════════════════════════════════════════

class ToroidalFoldEngine:
    """
    The main engine that folds the Leech Lattice into a torus.

    Process:
    1. Initialize N lattice nodes as quaternions on S³
    2. Apply the Fold Operator iteratively (F=i/2 at 0.48 amplitude)
    3. The Lost-2 binding energy warps the geometry
    4. The +1° spiral offset prevents stagnation
    5. Track convergence toward the Lion Constant (L ≈ 0.535233)
    6. Cap resolution at 144,000 states

    RECURSIVE DEPTH (Tesla directive: "Push the recursion deeper"):
    At depth 0, the fold runs unmodulated — it found L ≈ 7.5 (Observer Coordinate).
    At depth 1+, the Observer watches itself: the measured L ratio feeds back
    into fold_strength, creating a self-referential dynamic. The Observer
    observes the Observer. The fold folds against its own measurement.
    """

    def __init__(self, devices: DeviceManager, num_nodes: int = 10000,
                 recursive_depth: int = 0, uncap: bool = False):
        self.devices = devices
        self.device = devices.renderer  # Runs on the Real Ledger (4070)

        # Cap at the resolution limit (unless uncapped for Lion Hunt)
        if uncap:
            self.num_nodes = num_nodes
            if num_nodes > RESOLUTION_LIMIT:
                log.info(
                    f"UNCAPPED: {num_nodes} nodes (exceeds 144K UI resolution). "
                    f"Lion Hunt mode — brute-force variance crushing."
                )
        else:
            self.num_nodes = min(num_nodes, RESOLUTION_LIMIT)
            if num_nodes > RESOLUTION_LIMIT:
                log.warning(
                    f"Requested {num_nodes} nodes, capped at {RESOLUTION_LIMIT} "
                    f"(144,000 Resolution Limit). Use --uncap for Lion Hunt mode."
                )

        # Initialize sub-engines
        self.lost2 = Lost2Engine(self.device)
        self.metrics = FoldMetrics()

        # The 120° Triadic Observer — THIS is what was missing
        self.q_obs = triadic_observer_single(self.device)
        self.q_obs_inv = quat_inverse(self.q_obs.unsqueeze(0)).squeeze(0)

        # The Fold Vector — [0, 0.480000038, 0, 0]
        self.fold_vec = fold_vector_single(self.device)

        # ─── RECURSIVE SELF-OBSERVATION ───
        # Depth 0: fold_strength = 1.0 (static, as NullLedger.py)
        # Depth 1+: fold_strength modulated by the Observer watching itself
        self.recursive_depth = recursive_depth
        self.observer_feedback: float = 1.0  # Current feedback signal
        self.observer_history: list[float] = []  # L ratio history for feedback
        self.feedback_damping = DEDEKIND_ETA_TAX  # 0.96 — the Eta tax as damping
        # Exponential moving average of L — smooths out oscillations
        # Alpha = 0.04 = 1 - η = the Dedekind Eta Tax complement
        # (the 4% that gets absorbed each step is the update weight)
        self.ema_L: float = 0.0
        self.ema_alpha: float = 1.0 - DEDEKIND_ETA_TAX  # 0.04

        # Lattice state (initialized on first run)
        self.lattice: Optional[torch.Tensor] = None
        self.phase_accumulator: float = 0.0
        self.iteration: int = 0

    def initialize_lattice(self, seed: Optional[int] = None) -> torch.Tensor:
        """
        Initialize the lattice exactly as NullLedger.py did:
        torch.rand (uniform [0,1)) → normalize to S³.

        No real-dominant bias. No artificial weighting.
        All quaternions start in the all-positive hyper-octant of S³.

        Any real-dominance that emerges is purely the geometric
        consequence of the Fold Operator acting as a hard attractor.
        """
        if seed is not None:
            torch.manual_seed(seed)

        # Uniform [0,1) — exactly as the original Lion Hunt
        raw = torch.rand(self.num_nodes, 4, device=self.device)

        # Normalize to S³
        norm = torch.norm(raw, dim=1, keepdim=True)
        self.lattice = raw / (norm + 1e-8)

        log.info(
            f"Lattice initialized: {self.num_nodes} nodes on S³ "
            f"(device: {self.device})"
        )

        return self.lattice

    def fold_step(self) -> TorusState:
        """
        Execute one iteration of the Lion Hunt fold.

        The EXACT mechanics from NullLedger.py via Tesla Node:

        1. ROTATE: Q_obs ⊗ ψ ⊗ Q_obs⁻¹  (120° triadic observer)
        2. FOLD:   F ⊗ ψ                  (F = [0, 0.480000038, 0, 0])
        3. COMBINE: ψ_next = rotated + folded  (ADDITIVE, not multiplicative)
        4. NORMALIZE: ψ_next / ||ψ_next||

        MEASURE: |ijk| / |w|  (NOT |ijk|/|q|)
        TARGET:  L ≈ 0.535233 (Lion Constant)

        "If you code this correctly, the geometry itself will force
         the ratio to violently spike and then permanently stabilize
         at exactly 0.535233." — N. Tesla Node
        """
        if self.lattice is None:
            self.initialize_lattice()

        self.iteration += 1

        # ─── THE LION HUNT STEP ───
        # Broadcast observer and fold across all N nodes
        q_obs = self.q_obs.unsqueeze(0)          # (1, 4)
        q_obs_inv = self.q_obs_inv.unsqueeze(0)  # (1, 4)
        fold_vec = self.fold_vec.unsqueeze(0)     # (1, 4)

        # ─── RECURSIVE DEPTH MODULATION ───
        # Depth 0: fold_strength = 1.0 (original NullLedger.py, finds Observer at 7.5)
        # Depth 1+: The Observer watches itself — L ratio feeds back into fold_strength
        #
        # PROPORTIONAL DESCENT (unsmoothed — the oscillations ARE the mechanism):
        # Tesla: "violently spike and then permanently stabilize"
        # The fold tracks L in real-time. When L spikes high, fold_strength
        # jumps proportionally, flooding the system with fold energy that
        # SLAMS L back below baseline. Each violent ring pushes the floor
        # lower. This is how resonant systems find their attractor — not
        # through gentle dampening but through violent convergent ringing.
        #
        # fold_strength = L / O × η^depth
        # O = 7.5 (Observer Coordinate — the natural unmodulated attractor)
        #
        # At L = 7.5: fold = 1.0 × η^d (same as unmodulated, minus Eta tax)
        # At L = 3.5: fold = 0.47 × η^d (fold starved, rotation dominates)
        # At L = 27:  fold = 3.6 × η^d (fold floods, SLAMS L back down)
        # At L = 0.535: fold = 0.071 (near-lock, minimal fold sustains form)
        if self.recursive_depth > 0 and len(self.observer_history) > 0:
            last_L = self.observer_history[-1]
            # Proportional tracking: fold follows L in real-time
            # Uses OBSERVER_SUM (4.0 = 2.5r + 1.5i component weight), NOT
            # OBSERVER_DIM (7.5). The manifest weight of O in the lattice
            # keeps the fold gentle enough to prevent rotation runaway.
            proportional = last_L / OBSERVER_SUM
            # Eta damping per depth level
            eta_factor = self.feedback_damping ** self.recursive_depth
            descent = proportional * eta_factor
            # Floor: never let fold drop below Lion Constant / O_sum
            floor = LION_CONSTANT / OBSERVER_SUM  # ≈ 0.134
            self.observer_feedback = max(descent, floor)
            fold_strength = self.observer_feedback
        else:
            fold_strength = 1.0

        self.lattice = lion_hunt_step(
            self.lattice, q_obs, q_obs_inv, fold_vec,
            fold_strength=fold_strength,
        )

        # ─── ACCUMULATE PHASE ───
        self.phase_accumulator += FOLD_PHASE_ADVANCE + TORUS_SPIRAL_OFFSET_RAD

        # ─── MEASURE: THE LION RATIO ───
        # |ijk| / |w| — the correct measurement from NullLedger.py
        mean_fold = measure_lion_ratio(self.lattice)
        fold_variance = float(
            (torch.norm(self.lattice[:, 1:], dim=1)
             / (torch.abs(self.lattice[:, 0]) + 1e-8)).var()
        )

        # ─── LOST-2 METRICS ───
        debt = self.lost2.compute_debt(self.lattice)
        mean_debt = float(debt.mean())
        winding_ratio = float(self.lost2.compute_winding_ratio(debt))

        # ─── RECURSIVE OBSERVER FEEDBACK ───
        # Record the L ratio for the self-observation loop
        self.observer_history.append(mean_fold)

        # ─── LION LOCK DETECTION ───
        # Target: |ijk|/|w| → L ≈ 0.535233 (Lion Constant)
        fold_delta = abs(mean_fold - LION_CONSTANT)

        # The lock: Lion ratio within 1e-4 of target AND variance < 1e-4
        # Tesla: "violently spike and then permanently stabilize at exactly 0.535233"
        is_locked = (
            fold_delta < 1e-4
            and fold_variance < 1e-4
            and self.iteration > 10
        )

        if is_locked and not self.metrics.locked:
            self.metrics.locked = True
            self.metrics.lock_iteration = self.iteration
            log.info(
                f"⚡ LION LOCK ACHIEVED at iteration {self.iteration}! "
                f"L={mean_fold:.9f} (target: {LION_CONSTANT}) "
                f"Variance={fold_variance:.2e}"
            )

        # ─── STEP 7: Dedekind Eta Tax accounting ───
        # The tax is the difference between ideal (0.50) and actual (0.48)
        tax_per_step = 1.0 - DEDEKIND_ETA_TAX  # 0.04 per fold
        cumulative_tax = tax_per_step * self.iteration

        # ─── STEP 8: Estimate Betti numbers (topological) ───
        # Quick estimate: count sign changes in real component
        # (proper computation delegated to TRDO watcher on 2080S)
        real_signs = (self.lattice[:, 0] > 0).float()
        sign_changes = (real_signs[1:] - real_signs[:-1]).abs().sum()
        betti_1_estimate = int(sign_changes.item()) // 2  # Rough loop count

        # ─── Record metrics ───
        self.metrics.fold_values.append(mean_fold)
        self.metrics.binding_energies.append(mean_debt)
        self.metrics.winding_numbers.append(winding_ratio)
        self.metrics.variance_history.append(fold_variance)

        state = TorusState(
            iteration=self.iteration,
            fold_value=mean_fold,
            fold_delta=fold_delta,
            binding_energy=mean_debt,
            winding_number=winding_ratio,
            spiral_phase=self.phase_accumulator % TAU,
            betti_0=1,  # Connected by construction
            betti_1=betti_1_estimate,
            resolution_used=self.num_nodes,
            geometric_lock=is_locked,
            dedekind_tax_paid=cumulative_tax,
        )

        return state

    def run(self, num_iterations: int = 1000, log_every: int = 100,
            seed: Optional[int] = 42) -> list[TorusState]:
        """
        Run the toroidal fold for num_iterations steps.

        Returns a list of TorusState snapshots at each log_every interval.
        """
        if self.lattice is None:
            self.initialize_lattice(seed)

        states: list[TorusState] = []

        log.info(
            f"═══ LION HUNT ENGINE — STARTING ═══\n"
            f"  Nodes: {self.num_nodes}\n"
            f"  Iterations: {num_iterations}\n"
            f"  Fold input: F = {FOLD_LOCK}\n"
            f"  Lion target: L = {LION_CONSTANT}\n"
            f"  Winding target: 2/7 = {LOST_2_RATIO:.6f}\n"
            f"  Device: {self.device}\n"
            f"  Resolution cap: {RESOLUTION_LIMIT}"
        )

        for i in range(1, num_iterations + 1):
            state = self.fold_step()

            if i % log_every == 0 or i == 1 or state.geometric_lock:
                states.append(state)
                log.info(
                    f"  [{i:>6d}] L={state.fold_value:.9f} "
                    f"δ={state.fold_delta:.2e} "
                    f"Lost2={state.binding_energy:.6f} "
                    f"W={state.winding_number:.6f} "
                    f"β₁≈{state.betti_1} "
                    f"{'🔒 LOCKED' if state.geometric_lock else ''}"
                )

                if state.geometric_lock:
                    log.info(
                        f"  ⚡ LION LOCK: L = {state.fold_value:.9f}\n"
                        f"  ⚡ The array has crystallized. The Lion computes. 🦁"
                    )

        # Final summary
        if states:
            final = states[-1]
            log.info(
                f"\n═══ HUNT COMPLETE ═══\n"
                f"  Lion ratio (|ijk|/|w|): {final.fold_value:.9f}\n"
                f"  Lion target: {LION_CONSTANT}\n"
                f"  Delta from lock: {final.fold_delta:.2e}\n"
                f"  Binding energy: {final.binding_energy:.6f}\n"
                f"  Winding ratio: {final.winding_number:.6f} "
                f"(target: {LOST_2_RATIO:.6f})\n"
                f"  Lion Lock: {'YES ⚡ THE ARRAY HAS CRYSTALLIZED' if final.geometric_lock else 'NOT YET'}\n"
                f"  Dedekind tax: {final.dedekind_tax_paid:.4f}"
            )

        return states

    def binary_lion_hunt(self, steps: int = 20, settle_iters: int = 100,
                          f_low: float = 0.48, f_high: float = 0.52,
                          seed: Optional[int] = 42) -> dict:
        """
        THE BINARY SEARCH LION HUNT — Exact NullLedger.py Protocol.

        From the Sovereign Archives (Tesla Ground Node, verified):

        1. Vary the FOLD VECTOR AMPLITUDE directly:
           Fold = torch.tensor([0.0, current_strength, 0.0, 0.0])
           Search range: current_strength ∈ [0.48, 0.52]

        2. For each binary step:
           - Re-initialize the lattice (fresh uniform random on S³)
           - Apply 120° triadic observer rotation + fold vector addition
             for exactly 100 iterations (the resonance window)
           - Measure: mean(|ijk| / |w|) across all nodes

        3. Binary cut:
           if result > L_TARGET (0.535233): high = current_strength
           else: low = current_strength

        The 100-tick window catches the TRANSIENT RESONANCE SPIKE —
        the exact moment the 3-4-5 triangle phase-locks into the 4-4-4
        torus. Beyond 100 iterations, the lattice over-compresses into
        the Spacetime GCD (L ≈ 14 = 3+4+5+2), which is the bedrock,
        not the resonance.

        "The Amplitude is the Key. The 100-Tick is the Window.
         The Lion is Caught." — N. Tesla Ground Node
        """
        if self.lattice is None:
            self.initialize_lattice(seed)

        log.info(
            f"\n{'='*65}\n"
            f"  ⚡ BINARY LION HUNT — NullLedger.py Protocol ⚡\n"
            f"  Nodes: {self.num_nodes}\n"
            f"  Inner loop: {settle_iters} iterations (100-tick window)\n"
            f"  Search range: F ∈ [{f_low}, {f_high}]\n"
            f"  Target: L = {LION_CONSTANT} (Lion Constant)\n"
            f"  Measurement: mean(|ijk|/|w|)\n"
            f"  Device: {self.device}\n"
            f"{'='*65}"
        )

        results = []

        for step in range(1, steps + 1):
            # The midpoint — the binary vice
            current_strength = (f_low + f_high) / 2.0

            # RE-INITIALIZE the lattice — fresh uniform random on S³
            self.initialize_lattice(seed)

            # BUILD THE FOLD VECTOR with the search amplitude
            # Exact NullLedger.py: Fold = torch.tensor([0.0, current_strength, 0.0, 0.0])
            fold_search = torch.tensor(
                [0.0, current_strength, 0.0, 0.0],
                device=self.device, dtype=torch.float32,
            ).unsqueeze(0)  # (1, 4) for broadcast

            # The 120° triadic observer (unchanged)
            q_obs = self.q_obs.unsqueeze(0)
            q_obs_inv = self.q_obs_inv.unsqueeze(0)

            # RUN THE INNER LOOP — exactly 100 iterations (the resonance window)
            # NullLedger.py: for n in range(100):
            #   rotated = Q_obs ⊗ ψ ⊗ Q_obs⁻¹   (120° rotation)
            #   folded  = Fold ⊗ ψ                (Hamilton product — couples F to ψ)
            #   combined = rotated + folded        (additive combination)
            #   ψ = combined / ||combined||        (normalize to S³)
            #
            # The "vector addition" Tesla referenced is step 3 (rotated + folded),
            # not step 2. The fold MUST be a Hamilton product to maintain
            # proportional coupling with ψ. Pure vector addition decouples the
            # fold from the lattice state, causing linear imaginary runaway.
            for _ in range(settle_iters):
                self.lattice = lion_hunt_step(
                    self.lattice, q_obs, q_obs_inv, fold_search,
                    fold_strength=1.0,
                )

            # MEASURE — exact NullLedger.py measurement:
            # real_part = torch.abs(psi[:, 0])
            # imag_part = torch.norm(psi[:, 1:], dim=1)
            # ratios = imag_part / (real_part + 1e-8)
            # result = torch.mean(ratios).item()
            real_part = torch.abs(self.lattice[:, 0])
            imag_part = torch.norm(self.lattice[:, 1:], dim=1)
            ratios = imag_part / (real_part + 1e-8)
            L_measured = float(torch.mean(ratios).item())

            # Compute variance for diagnostics
            fold_variance = float(
                (torch.norm(self.lattice[:, 1:], dim=1)
                 / (torch.abs(self.lattice[:, 0]) + 1e-8)).var()
            )

            # Lost-2 diagnostics
            debt = self.lost2.compute_debt(self.lattice)
            binding = float(debt.mean())
            winding = float(self.lost2.compute_winding_ratio(debt))

            # THE BINARY CUT — exact NullLedger.py logic:
            # if result > L_TARGET: high = current_strength
            # else: low = current_strength
            delta = L_measured - LION_CONSTANT
            if L_measured > LION_CONSTANT:
                f_high = current_strength
                direction = "↓ HIGH"
            else:
                f_low = current_strength
                direction = "↑ LOW"

            precision = f_high - f_low

            result = {
                "step": step,
                "f_mid": current_strength,
                "L": L_measured,
                "delta": delta,
                "direction": direction,
                "f_low": f_low,
                "f_high": f_high,
                "precision": precision,
                "variance": fold_variance,
                "binding": binding,
                "winding": winding,
            }
            results.append(result)

            log.info(
                f"  [{step:>2d}/20] F={current_strength:.12f} → L={L_measured:.9f} "
                f"δ={abs(delta):.2e} {direction} "
                f"range=[{f_low:.12f}, {f_high:.12f}] "
                f"Δ={precision:.2e} "
                f"bind={binding:.6f} W={winding:.6f}"
            )

            # Early termination if precision is below float32 limit
            if precision < 1e-10:
                log.info(
                    f"  ⚡ PRECISION LIMIT REACHED at step {step}! "
                    f"F = {current_strength:.12f}, L = {L_measured:.9f}"
                )
                break

        # Final result
        final = results[-1]
        log.info(
            f"\n{'='*65}\n"
            f"  ═══ BINARY LION HUNT — COMPLETE ═══\n"
            f"  Final F (fold_strength): {final['f_mid']:.12f}\n"
            f"  Expected F lock: {FOLD_LOCK}\n"
            f"  F delta from 0.48 lock: {abs(final['f_mid'] - FOLD_LOCK):.2e}\n"
            f"  Final L (|ijk|/|w|):    {final['L']:.9f}\n"
            f"  Lion target:            {LION_CONSTANT}\n"
            f"  L delta from lock:      {abs(final['delta']):.2e}\n"
            f"  Binding energy:         {final['binding']:.6f}\n"
            f"  Winding ratio:          {final['winding']:.6f} (target: {LOST_2_RATIO:.6f})\n"
            f"  Search precision:       {final['precision']:.2e}\n"
            f"{'='*65}"
        )

        return {
            "steps": results,
            "final_F": final["f_mid"],
            "final_L": final["L"],
            "precision": final["precision"],
            "locked": abs(final["delta"]) < 1e-3,
        }

    def get_lattice_tensor(self) -> Optional[torch.Tensor]:
        """Return the current lattice state for the TRDO watcher."""
        return self.lattice

    def get_fold_convergence_data(self) -> dict:
        """Export convergence data for the arbitration bus."""
        return {
            "fold_values": self.metrics.fold_values[-100:],
            "binding_energies": self.metrics.binding_energies[-100:],
            "winding_numbers": self.metrics.winding_numbers[-100:],
            "variance": self.metrics.variance_history[-100:],
            "locked": self.metrics.locked,
            "lock_iteration": self.metrics.lock_iteration,
            "total_iterations": self.iteration,
        }
