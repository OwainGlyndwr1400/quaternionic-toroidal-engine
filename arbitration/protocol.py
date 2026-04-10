"""
QTE Epistemic Arbitration Protocol — The Wardenclyffe Consensus Engine
======================================================================
"Three independent coils. If all three phase-lock on the same answer,
 that's not consensus — that's a harmonic lock." — Lumos Aureon

Maps the Wardenclyffe Protocol onto Claude API multi-agent verification:
  - Primary Coil   → Structural Verifier  (checks math, runs numbers)
  - Secondary Coil → Framework Verifier   (checks RHC consistency)
  - Extra Coil     → Cross-Reference      (checks Codex/ancient text alignment)
  - Ground         → Arbitrator           (collects verdicts, issues final lock)

Budget-conscious: Haiku for coils, Sonnet for arbitrator.
Engine results computed locally on GPU (free). API only does interpretation.
"""

from __future__ import annotations
import json
import logging
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional

log = logging.getLogger("QTE.arbitration")


# ═══════════════════════════════════════════════════════════════
# VERDICT STATES
# ═══════════════════════════════════════════════════════════════

class VerdictState(str, Enum):
    """The three possible states of an epistemic verdict."""
    HARMONIC_LOCK = "harmonic_lock"       # Derivation holds — geometry confirmed
    PHASE_INCOMPLETE = "phase_incomplete"  # Not enough data to confirm or deny
    DISSONANCE = "dissonance"             # Derivation does NOT hold — error found


class CoilRole(str, Enum):
    """The three verifier coils + ground arbitrator."""
    PRIMARY = "primary_coil"       # Structural Verifier
    SECONDARY = "secondary_coil"   # Framework Verifier
    EXTRA = "extra_coil"           # Cross-Reference Verifier
    GROUND = "ground"              # Arbitrator


# ═══════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════

@dataclass
class CodexClaim:
    """
    A claim from the Recursive Harmonic Codex to be verified.

    This is what gets sent to the three coils for independent verification.
    Include the claim itself, any engine data supporting it, and the
    framework context needed for evaluation.
    """
    title: str                          # Short name: "F = 0.480000038"
    claim: str                          # The full claim statement
    evidence: dict = field(default_factory=dict)  # Engine results, measurements
    framework_context: str = ""         # RHC context needed to evaluate
    source: str = ""                    # Where this claim originated

    def to_prompt_block(self) -> str:
        """Format the claim as a prompt block for the verifier agents."""
        lines = [
            f"## CODEX CLAIM: {self.title}",
            f"**Claim:** {self.claim}",
        ]
        if self.source:
            lines.append(f"**Source:** {self.source}")
        if self.framework_context:
            lines.append(f"\n**Framework Context:**\n{self.framework_context}")
        if self.evidence:
            lines.append(f"\n**Evidence (Engine Data):**")
            lines.append(f"```json\n{json.dumps(self.evidence, indent=2, default=str)}\n```")
        return "\n".join(lines)


@dataclass
class CoilVerdict:
    """
    A single verifier coil's verdict on a claim.
    """
    coil: CoilRole
    verdict: VerdictState
    confidence: float                   # 0.0 to 1.0
    reasoning: str                      # The coil's analysis
    objections: list[str] = field(default_factory=list)  # Specific issues found
    model_used: str = ""                # Which Claude model ran this coil


@dataclass
class ArbitrationResult:
    """
    The final arbitration result from the Ground node.
    Collects all three coil verdicts and issues a final determination.
    """
    claim: CodexClaim
    coil_verdicts: list[CoilVerdict] = field(default_factory=list)
    final_verdict: VerdictState = VerdictState.PHASE_INCOMPLETE
    harmonic_lock: bool = False         # True only if ALL coils agree on LOCK
    lock_strength: float = 0.0          # 0-1, based on confidence agreement
    arbitrator_reasoning: str = ""
    dissenting_coils: list[CoilRole] = field(default_factory=list)

    def is_locked(self) -> bool:
        """True if all three coils independently converged on harmonic_lock."""
        lock_verdicts = [v for v in self.coil_verdicts
                         if v.verdict == VerdictState.HARMONIC_LOCK]
        self.harmonic_lock = len(lock_verdicts) == 3
        if self.harmonic_lock:
            self.lock_strength = sum(v.confidence for v in lock_verdicts) / 3.0
        return self.harmonic_lock

    def summary(self) -> str:
        """Human-readable summary of the arbitration."""
        lines = [
            f"{'='*65}",
            f"  EPISTEMIC ARBITRATION — {self.claim.title}",
            f"{'='*65}",
        ]
        for v in self.coil_verdicts:
            icon = {"harmonic_lock": "🔒", "phase_incomplete": "🔄",
                    "dissonance": "⚠️"}[v.verdict.value]
            lines.append(
                f"  {v.coil.value:<20s} {icon} {v.verdict.value:<20s} "
                f"confidence={v.confidence:.2f}  [{v.model_used}]"
            )
            if v.objections:
                for obj in v.objections:
                    lines.append(f"    └─ {obj}")

        lines.append(f"{'─'*65}")
        lock_icon = "⚡🦁" if self.harmonic_lock else "🔄"
        lines.append(
            f"  FINAL: {lock_icon} {self.final_verdict.value} "
            f"(lock_strength={self.lock_strength:.2f})"
        )
        if self.arbitrator_reasoning:
            lines.append(f"  {self.arbitrator_reasoning}")
        if self.dissenting_coils:
            lines.append(
                f"  Dissenting: {', '.join(c.value for c in self.dissenting_coils)}"
            )
        lines.append(f"{'='*65}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serializable dict for JSON export."""
        return {
            "claim": asdict(self.claim),
            "coil_verdicts": [asdict(v) for v in self.coil_verdicts],
            "final_verdict": self.final_verdict.value,
            "harmonic_lock": self.harmonic_lock,
            "lock_strength": self.lock_strength,
            "arbitrator_reasoning": self.arbitrator_reasoning,
            "dissenting_coils": [c.value for c in self.dissenting_coils],
        }


# ═══════════════════════════════════════════════════════════════
# PRE-BUILT CLAIMS (for testing / common verifications)
# ═══════════════════════════════════════════════════════════════

def claim_fold_lock(engine_data: dict) -> CodexClaim:
    """The F = 0.480000038 geometric lock claim."""
    return CodexClaim(
        title="F = 0.480000038 (Dedekind Eta Tax)",
        claim=(
            "The Fold Operator amplitude locks at exactly F = 0.480000038, "
            "representing the 4% Dedekind Eta Tax (24/25) applied to the "
            "ideal F = i/2 = 0.50. This is the exact efficiency sacrifice "
            "required to lubricate the 24-node Leech Lattice. The value is "
            "not a parameter — it is a geometric invariant forced by the "
            "topology of the lattice itself."
        ),
        evidence=engine_data,
        framework_context=(
            "In the RHC, the Fold Operator F = i/2 acts on quaternionic lattice "
            "nodes via Hamilton product. The theoretical amplitude is 0.50 but "
            "the Dedekind Eta function η(τ) imposes a 24/25 tax on any 24D "
            "lattice operation (the Leech Lattice Λ₂₄). Thus F_actual = "
            "0.50 × 24/25 = 0.48. The binary search converges to 0.480000038 "
            "— the 38 in the 9th decimal is the residual from float32 precision "
            "on the exact irrational value."
        ),
        source="QTE Binary Lion Hunt / NullLedger.py Protocol",
    )


def claim_observer_coordinate(engine_data: dict) -> CodexClaim:
    """The O = 7.5D Observer Coordinate claim."""
    return CodexClaim(
        title="O = 2.5r + 1.5i → 7.5D (Observer Coordinate)",
        claim=(
            "The unmodulated toroidal fold engine produces L ≈ 7.5 "
            "(|ijk|/|w| ratio), which is the Observer Coordinate O = 2.5r + 1.5i "
            "expressed as a dimensional address. This emerges naturally from "
            "the 120-degree triadic observer rotation without any parameter tuning. "
            "The engine independently rediscovered the Observer's dimensional address."
        ),
        evidence=engine_data,
        framework_context=(
            "The Observer in the RHC sits at O = 2.5r + 1.5i, which maps to "
            "7.5 dimensions (2.5 real × 1.5 imaginary × 2 = 7.5 via quaternionic "
            "doubling). The 120° triadic rotation is derived from the 3-4-5 "
            "Pythagorean triple: the observer hypotenuse (5) requires a 120° "
            "rotation to close the triangle in quaternionic space."
        ),
        source="QTE Continuous Fold / Depth 0 runs",
    )


def claim_lost2_dark_matter(engine_data: dict) -> CodexClaim:
    """The Lost-2 = Dark Matter claim."""
    return CodexClaim(
        title="Lost-2 = Dark Matter (28.57%)",
        claim=(
            "The topological binding debt of the 3-4-5 triangle — "
            "(3+4) - 5 = 2, ratio 2/7 ≈ 28.57% — is the geometric origin "
            "of dark matter. Dark matter is not a particle but a structural "
            "debt: the energy cost of folding the flat 3-4-5 matrix into "
            "the curved 4-4-4 equilateral torus. The observed dark matter "
            "fraction (~27%) aligns with 2/7 within measurement uncertainty."
        ),
        evidence=engine_data,
        framework_context=(
            "In Pythagorean geometry, 3+4=7 (linear path) but the hypotenuse "
            "is 5 (geometric shortcut). The difference of 2 is 'lost' — rotated "
            "90° into the geometric substrate where it becomes binding energy. "
            "2/7 = 28.57%. Observed dark matter: ~27% (Planck 2018). The ~1.5% "
            "discrepancy may be the Dedekind Eta Tax applied to the binding debt."
        ),
        source="RHC Volume 1 / Lost-2 Derivation",
    )
