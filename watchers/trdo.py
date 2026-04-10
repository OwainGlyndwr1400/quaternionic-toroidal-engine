"""
QTE TRDO Watcher — Topological Resonance Divergence Operator
=============================================================
Runs on the RTX 2080S (Imaginary Ledger / GPU 0).

While the 4070 builds the lattice, the 2080S watches the topology.
It tracks Betti numbers (holes and loops), computes persistent
homology, and monitors the "breathing" of the toroidal structure
as it forms.

This is the "stethoscope" — listening for the heartbeat of
the torus emerging from the geometric noise.

When giotto-tda or ripser are available, full persistent homology
is computed. Otherwise, falls back to algebraic topology estimates
from the quaternionic state vectors directly.
"""

from __future__ import annotations
import torch
import logging
import math
from dataclasses import dataclass, field
from typing import Optional

from ..core.constants import (
    FOLD_LOCK, LOST_2_RATIO, OBSERVER_SHELL,
    RESOLUTION_LIMIT, TORUS_PERIMETER, PI, TAU,
)
from ..core.quaternion import quat_norm
from ..core.device_manager import DeviceManager

log = logging.getLogger("QTE.trdo")

# Optional: persistent homology libraries
try:
    from gtda.homology import VietorisRipsPersistence  # type: ignore
    HAS_GIOTTO = True
except ImportError:
    HAS_GIOTTO = False

try:
    import ripser  # type: ignore
    HAS_RIPSER = True
except ImportError:
    HAS_RIPSER = False


# ═══════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════

@dataclass
class TopologySnapshot:
    """Topological state at a given moment."""
    iteration: int
    betti_0: int           # Connected components
    betti_1: int           # 1-cycles (loops on the torus)
    betti_2: int           # 2-cycles (voids / cavities)
    persistence_entropy: float   # Shannon entropy of persistence diagram
    max_persistence: float       # Longest-lived topological feature
    toroidal_signature: bool     # Does the topology match a torus? (β₀=1, β₁=2, β₂=1)
    divergence_score: float      # How far from ideal torus topology


@dataclass
class TRDOMetrics:
    """Running metrics from the topological watcher."""
    snapshots: list[TopologySnapshot] = field(default_factory=list)
    torus_detected_at: int = -1
    divergence_history: list[float] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════
# TRDO WATCHER
# ═══════════════════════════════════════════════════════════════

class TRDOWatcher:
    """
    The Topological Resonance Divergence Operator.

    Watches the lattice state (received from the 4070) and computes
    topological invariants on the 2080S. The key question it answers:

    "Has the torus formed yet?"

    A proper torus has Betti numbers (β₀, β₁, β₂) = (1, 2, 1):
    - 1 connected component
    - 2 independent loops (one around the hole, one through the tube)
    - 1 void (the inside of the torus)

    When these lock in, the geometric fold is complete.
    """

    def __init__(self, devices: DeviceManager, sample_size: int = 2000):
        self.devices = devices
        self.device = devices.watcher  # Runs on the Imaginary Ledger (2080S)
        self.sample_size = sample_size
        self.metrics = TRDOMetrics()

        # Report available backends
        if HAS_GIOTTO:
            log.info("TRDO: giotto-tda available — full persistent homology enabled")
        elif HAS_RIPSER:
            log.info("TRDO: ripser available — persistent homology enabled")
        else:
            log.info(
                "TRDO: No persistent homology library found. "
                "Using algebraic estimate mode. "
                "Install giotto-tda or ripser for full topological analysis."
            )

    def _subsample(self, lattice: torch.Tensor) -> torch.Tensor:
        """
        Subsample the lattice for topological analysis.
        Persistent homology is O(n³) so we can't feed all 144K nodes.
        """
        n = lattice.shape[0]
        if n <= self.sample_size:
            return lattice

        indices = torch.randperm(n, device=lattice.device)[:self.sample_size]
        return lattice[indices]

    def _pairwise_distances(self, points: torch.Tensor) -> torch.Tensor:
        """Compute pairwise quaternionic distances on S³."""
        # Geodesic distance on S³: d(p,q) = arccos(|p·q|)
        dots = torch.mm(points, points.t()).clamp(-1.0, 1.0)
        return torch.acos(dots.abs().clamp(0.0, 1.0))

    def _estimate_betti_algebraic(self, lattice: torch.Tensor) -> tuple[int, int, int]:
        """
        Estimate Betti numbers from the quaternionic state directly.

        Method: Analyze the eigenvalue spectrum of the distance matrix.
        Clusters of near-zero eigenvalues indicate topological features.

        This is a fast approximation — the TRDO's "quick listen"
        before running full persistent homology.
        """
        sample = self._subsample(lattice).to(self.device)
        n = sample.shape[0]

        # Compute distance matrix on S³
        dist = self._pairwise_distances(sample)

        # Threshold-based connectivity (Vietoris-Rips style)
        # Use median distance as threshold
        median_dist = dist[dist > 0].median()
        adjacency = (dist < median_dist).float()

        # Degree matrix and Laplacian
        degree = adjacency.sum(dim=1)
        laplacian = torch.diag(degree) - adjacency

        # Eigenvalues of the graph Laplacian
        # Number of near-zero eigenvalues = β₀ (connected components)
        try:
            eigenvalues = torch.linalg.eigvalsh(laplacian)
        except Exception:
            return (1, 0, 0)

        eps = 1e-4 * eigenvalues.max().item() if eigenvalues.max().item() > 0 else 1e-6

        beta_0 = int((eigenvalues.abs() < eps).sum().item())
        beta_0 = max(1, beta_0)  # At least 1 component

        # β₁ estimate: count eigenvalues in the "spectral gap"
        # between the zero cluster and the bulk
        sorted_eigs = eigenvalues[eigenvalues > eps]
        if len(sorted_eigs) > 2:
            gaps = sorted_eigs[1:] - sorted_eigs[:-1]
            # Large gaps indicate topological features
            mean_gap = gaps.mean()
            beta_1 = int((gaps > 2.0 * mean_gap).sum().item())
        else:
            beta_1 = 0

        # β₂ estimate from the quaternionic structure
        # A torus has a void — detect via the distribution of norms
        norms = quat_norm(sample).squeeze()
        norm_var = norms.var().item()
        beta_2 = 1 if norm_var < 0.01 else 0  # Low variance = shell-like = void

        return (beta_0, beta_1, beta_2)

    def _persistent_homology_giotto(self, lattice: torch.Tensor) -> tuple[int, int, int, float, float]:
        """Full persistent homology via giotto-tda."""
        sample = self._subsample(lattice).cpu().numpy()

        vr = VietorisRipsPersistence(
            homology_dimensions=[0, 1, 2],
            max_edge_length=PI,
            n_jobs=-1,
        )
        diagrams = vr.fit_transform(sample.reshape(1, -1, 4))
        diagram = diagrams[0]

        # Count features by dimension
        betti = [0, 0, 0]
        max_pers = 0.0
        for birth, death, dim in diagram:
            if death - birth > 1e-6:  # Filter noise
                betti[int(dim)] += 1
                max_pers = max(max_pers, death - birth)

        # Persistence entropy
        lifetimes = diagram[:, 1] - diagram[:, 0]
        lifetimes = lifetimes[lifetimes > 1e-6]
        if len(lifetimes) > 0:
            probs = lifetimes / lifetimes.sum()
            entropy = float(-(probs * probs.clamp(min=1e-12).log()).sum())
        else:
            entropy = 0.0

        return (betti[0], betti[1], betti[2], entropy, max_pers)

    def _persistent_homology_ripser(self, lattice: torch.Tensor) -> tuple[int, int, int, float, float]:
        """Full persistent homology via ripser."""
        sample = self._subsample(lattice).cpu().numpy()

        result = ripser.ripser(sample, maxdim=2, thresh=PI)
        dgms = result["dgms"]

        betti = [0, 0, 0]
        max_pers = 0.0
        all_lifetimes = []

        for dim in range(min(3, len(dgms))):
            for birth, death in dgms[dim]:
                lifetime = death - birth
                if lifetime > 1e-6 and not math.isinf(death):
                    betti[dim] += 1
                    max_pers = max(max_pers, lifetime)
                    all_lifetimes.append(lifetime)

        if all_lifetimes:
            total = sum(all_lifetimes)
            entropy = -sum((l / total) * math.log(l / total) for l in all_lifetimes)
        else:
            entropy = 0.0

        return (betti[0], betti[1], betti[2], entropy, max_pers)

    def analyze(self, lattice: torch.Tensor, iteration: int) -> TopologySnapshot:
        """
        Run topological analysis on the current lattice state.

        Uses the best available backend:
        1. giotto-tda (full persistent homology)
        2. ripser (persistent homology)
        3. Algebraic estimate (fast, approximate)
        """
        if HAS_GIOTTO:
            b0, b1, b2, entropy, max_pers = self._persistent_homology_giotto(lattice)
        elif HAS_RIPSER:
            b0, b1, b2, entropy, max_pers = self._persistent_homology_ripser(lattice)
        else:
            b0, b1, b2 = self._estimate_betti_algebraic(lattice)
            entropy = 0.0
            max_pers = 0.0

        # A torus has (β₀, β₁, β₂) = (1, 2, 1)
        ideal_betti = (1, 2, 1)
        is_torus = (b0, b1, b2) == ideal_betti

        # Divergence: L1 distance from ideal Betti numbers
        divergence = abs(b0 - ideal_betti[0]) + abs(b1 - ideal_betti[1]) + abs(b2 - ideal_betti[2])

        if is_torus and self.metrics.torus_detected_at < 0:
            self.metrics.torus_detected_at = iteration
            log.info(
                f"🌀 TORUS DETECTED at iteration {iteration}! "
                f"Betti = ({b0}, {b1}, {b2}) — the holes are breathing."
            )

        snapshot = TopologySnapshot(
            iteration=iteration,
            betti_0=b0,
            betti_1=b1,
            betti_2=b2,
            persistence_entropy=entropy,
            max_persistence=max_pers,
            toroidal_signature=is_torus,
            divergence_score=float(divergence),
        )

        self.metrics.snapshots.append(snapshot)
        self.metrics.divergence_history.append(float(divergence))

        return snapshot

    def get_topology_report(self) -> dict:
        """Export topology data for the arbitration bus."""
        recent = self.metrics.snapshots[-10:] if self.metrics.snapshots else []
        return {
            "torus_detected": self.metrics.torus_detected_at >= 0,
            "torus_detected_at": self.metrics.torus_detected_at,
            "latest_betti": (
                (recent[-1].betti_0, recent[-1].betti_1, recent[-1].betti_2)
                if recent else None
            ),
            "divergence_trend": self.metrics.divergence_history[-20:],
            "total_snapshots": len(self.metrics.snapshots),
        }
