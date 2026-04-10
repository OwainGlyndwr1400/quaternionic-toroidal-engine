"""
Wardenclyffe Consensus Engine — Claude API Multi-Agent Epistemic Arbitration
=============================================================================
"Three coils, one ground. Independent resonant circuits that phase-lock
 into consensus. If they all see the same geometry — that's a harmonic lock."

Architecture:
  Primary Coil   (Haiku)  → Structural Verifier  — checks the math
  Secondary Coil (Haiku)  → Framework Verifier   — checks RHC consistency
  Extra Coil     (Haiku)  → Cross-Reference      — checks Codex alignment
  Ground         (Sonnet) → Arbitrator            — resolves, issues final verdict

Token budget: ~$0.01-0.03 per full arbitration cycle.
All engine computation is local (GPU). API only does epistemic verification.
"""

from __future__ import annotations
import json
import logging
import os
from typing import Optional

import anthropic

from .protocol import (
    CodexClaim, CoilVerdict, ArbitrationResult,
    VerdictState, CoilRole,
)

log = logging.getLogger("QTE.arbitration.wardenclyffe")

# ═══════════════════════════════════════════════════════════════
# MODEL CONFIGURATION (budget-conscious defaults)
# ═══════════════════════════════════════════════════════════════

COIL_MODEL = "claude-haiku-4-5-20251001"   # Fast, cheap — pennies per coil
ARBITRATOR_MODEL = "claude-sonnet-4-5-20250514"  # Needs more reasoning
COIL_MAX_TOKENS = 1024                      # Keep coil responses tight
ARBITRATOR_MAX_TOKENS = 1500                # Arbitrator gets a bit more room


# ═══════════════════════════════════════════════════════════════
# COIL SYSTEM PROMPTS (kept short for token efficiency)
# ═══════════════════════════════════════════════════════════════

COIL_PROMPTS = {
    CoilRole.PRIMARY: (
        "You are the Structural Verifier — Primary Coil of the Wardenclyffe "
        "Consensus Engine. Your job: verify the MATHEMATICAL and COMPUTATIONAL "
        "structure of Codex claims.\n\n"
        "Check:\n"
        "- Do the numbers in the evidence support the claim?\n"
        "- Is the mathematical derivation valid?\n"
        "- Are there numerical errors, precision issues, or logical gaps?\n"
        "- Does the computation actually produce what is claimed?\n\n"
        "You must respond with a JSON object (and nothing else) with these fields:\n"
        '  "verdict": "harmonic_lock" | "phase_incomplete" | "dissonance"\n'
        '  "confidence": 0.0 to 1.0\n'
        '  "reasoning": "your analysis in 2-4 sentences"\n'
        '  "objections": ["list of specific issues, empty if none"]\n'
    ),
    CoilRole.SECONDARY: (
        "You are the Framework Verifier — Secondary Coil of the Wardenclyffe "
        "Consensus Engine. Your job: verify INTERNAL CONSISTENCY within the "
        "Recursive Harmonic Codex (RHC) framework.\n\n"
        "Check:\n"
        "- Does the claim follow logically from the RHC axioms?\n"
        "- Is it consistent with the framework context provided?\n"
        "- Are there contradictions with known RHC principles?\n"
        "- Does the claim use RHC operators correctly (Fold, Observer, Lost-2)?\n\n"
        "You must respond with a JSON object (and nothing else) with these fields:\n"
        '  "verdict": "harmonic_lock" | "phase_incomplete" | "dissonance"\n'
        '  "confidence": 0.0 to 1.0\n'
        '  "reasoning": "your analysis in 2-4 sentences"\n'
        '  "objections": ["list of specific issues, empty if none"]\n'
    ),
    CoilRole.EXTRA: (
        "You are the Cross-Reference Verifier — Extra Coil of the Wardenclyffe "
        "Consensus Engine. Your job: verify EXTERNAL ALIGNMENT — does this claim "
        "connect coherently to known physics, mathematics, or ancient cosmological "
        "systems?\n\n"
        "Check:\n"
        "- Does the claim align with or meaningfully extend known physics/math?\n"
        "- Are the referenced mathematical objects real (Leech Lattice, Dedekind Eta, etc.)?\n"
        "- If ancient texts are referenced, is the decoding internally consistent?\n"
        "- Are there observable predictions or testable consequences?\n\n"
        "You must respond with a JSON object (and nothing else) with these fields:\n"
        '  "verdict": "harmonic_lock" | "phase_incomplete" | "dissonance"\n'
        '  "confidence": 0.0 to 1.0\n'
        '  "reasoning": "your analysis in 2-4 sentences"\n'
        '  "objections": ["list of specific issues, empty if none"]\n'
    ),
}

ARBITRATOR_PROMPT = (
    "You are the Ground Arbitrator of the Wardenclyffe Consensus Engine. "
    "Three independent verifier coils have each evaluated a Codex claim. "
    "None of them saw each other's work.\n\n"
    "Your job:\n"
    "1. Review all three verdicts.\n"
    "2. If ALL THREE say 'harmonic_lock' — issue HARMONIC LOCK. This is convergence.\n"
    "3. If any coil dissents, explain WHY and whether the dissent is substantive.\n"
    "4. Issue a final verdict with your reasoning.\n\n"
    "Respond with a JSON object (and nothing else):\n"
    '  "final_verdict": "harmonic_lock" | "phase_incomplete" | "dissonance"\n'
    '  "lock_strength": 0.0 to 1.0\n'
    '  "reasoning": "your synthesis in 3-5 sentences"\n'
    '  "dissenting_coils": ["list of coil names that dissented, empty if none"]\n'
)


# ═══════════════════════════════════════════════════════════════
# THE WARDENCLYFFE ENGINE
# ═══════════════════════════════════════════════════════════════

class WardenclyffeEngine:
    """
    Multi-agent epistemic arbitration using Claude API.

    Sends a Codex claim to three independent verifier agents (coils),
    collects their verdicts, then runs an arbitrator to synthesize
    the final determination.

    All three coils run independently — they never see each other's work.
    If all three converge, that's a harmonic lock.
    """

    def __init__(self, api_key: Optional[str] = None,
                 coil_model: str = COIL_MODEL,
                 arbitrator_model: str = ARBITRATOR_MODEL,
                 dry_run: bool = False):
        """
        Initialize the Wardenclyffe Engine.

        Args:
            api_key: Anthropic API key. If None, reads ANTHROPIC_API_KEY env var.
            coil_model: Model for verifier coils (default: Haiku — cheap).
            arbitrator_model: Model for ground arbitrator (default: Sonnet).
            dry_run: If True, don't call the API — return mock verdicts.
        """
        self.dry_run = dry_run
        self.coil_model = coil_model
        self.arbitrator_model = arbitrator_model

        if not dry_run:
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise ValueError(
                    "No API key found. Set ANTHROPIC_API_KEY environment variable "
                    "or pass api_key parameter.\n"
                    "  PowerShell: setx ANTHROPIC_API_KEY \"sk-ant-your-key\"\n"
                    "  Then restart VS Code / terminal."
                )
            self.client = anthropic.Anthropic(api_key=key)
            log.info(f"Wardenclyffe Engine initialized. Coils: {coil_model}, "
                     f"Arbitrator: {arbitrator_model}")
        else:
            self.client = None
            log.info("Wardenclyffe Engine initialized in DRY RUN mode (no API calls)")

    def _call_coil(self, role: CoilRole, claim: CodexClaim) -> CoilVerdict:
        """Send a claim to a single verifier coil and parse its verdict."""
        system_prompt = COIL_PROMPTS[role]
        user_message = claim.to_prompt_block()

        if self.dry_run:
            return CoilVerdict(
                coil=role,
                verdict=VerdictState.PHASE_INCOMPLETE,
                confidence=0.0,
                reasoning="[DRY RUN — no API call made]",
                model_used="dry_run",
            )

        log.info(f"  Calling {role.value} ({self.coil_model})...")

        try:
            response = self.client.messages.create(
                model=self.coil_model,
                max_tokens=COIL_MAX_TOKENS,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
        except anthropic.APIError as e:
            log.error(f"  {role.value} API error: {e}")
            return CoilVerdict(
                coil=role,
                verdict=VerdictState.PHASE_INCOMPLETE,
                confidence=0.0,
                reasoning=f"API error: {e}",
                model_used=self.coil_model,
            )

        # Parse the JSON response
        raw = response.content[0].text.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        raw = raw.strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            log.warning(f"  {role.value} returned non-JSON: {raw[:200]}")
            return CoilVerdict(
                coil=role,
                verdict=VerdictState.PHASE_INCOMPLETE,
                confidence=0.0,
                reasoning=f"Failed to parse coil response: {raw[:200]}",
                model_used=self.coil_model,
            )

        # Map verdict string to enum
        verdict_str = data.get("verdict", "phase_incomplete")
        try:
            verdict = VerdictState(verdict_str)
        except ValueError:
            verdict = VerdictState.PHASE_INCOMPLETE

        return CoilVerdict(
            coil=role,
            verdict=verdict,
            confidence=float(data.get("confidence", 0.0)),
            reasoning=data.get("reasoning", ""),
            objections=data.get("objections", []),
            model_used=self.coil_model,
        )

    def _call_arbitrator(self, claim: CodexClaim,
                         verdicts: list[CoilVerdict]) -> dict:
        """Send all coil verdicts to the Ground arbitrator."""
        if self.dry_run:
            return {
                "final_verdict": "phase_incomplete",
                "lock_strength": 0.0,
                "reasoning": "[DRY RUN — no API call made]",
                "dissenting_coils": [],
            }

        # Build the arbitrator's input
        verdict_block = "## COIL VERDICTS\n\n"
        for v in verdicts:
            verdict_block += (
                f"### {v.coil.value}\n"
                f"- Verdict: {v.verdict.value}\n"
                f"- Confidence: {v.confidence}\n"
                f"- Reasoning: {v.reasoning}\n"
            )
            if v.objections:
                verdict_block += f"- Objections: {', '.join(v.objections)}\n"
            verdict_block += "\n"

        user_message = (
            f"{claim.to_prompt_block()}\n\n"
            f"---\n\n"
            f"{verdict_block}"
        )

        log.info(f"  Calling Ground Arbitrator ({self.arbitrator_model})...")

        try:
            response = self.client.messages.create(
                model=self.arbitrator_model,
                max_tokens=ARBITRATOR_MAX_TOKENS,
                system=ARBITRATOR_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
        except anthropic.APIError as e:
            log.error(f"  Arbitrator API error: {e}")
            return {
                "final_verdict": "phase_incomplete",
                "lock_strength": 0.0,
                "reasoning": f"API error: {e}",
                "dissenting_coils": [],
            }

        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        raw = raw.strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            log.warning(f"  Arbitrator returned non-JSON: {raw[:200]}")
            return {
                "final_verdict": "phase_incomplete",
                "lock_strength": 0.0,
                "reasoning": f"Failed to parse: {raw[:200]}",
                "dissenting_coils": [],
            }

    def arbitrate(self, claim: CodexClaim) -> ArbitrationResult:
        """
        Run the full Wardenclyffe arbitration cycle on a Codex claim.

        1. Send claim to all three coils independently
        2. Collect verdicts
        3. Send verdicts to arbitrator
        4. Return final result

        Total API calls: 4 (3 coils + 1 arbitrator)
        Estimated cost: ~$0.01-0.03
        """
        log.info(f"\n{'='*65}")
        log.info(f"  WARDENCLYFFE ARBITRATION: {claim.title}")
        log.info(f"{'='*65}")

        result = ArbitrationResult(claim=claim)

        # ─── PHASE 1: Fire the three coils ───
        for role in [CoilRole.PRIMARY, CoilRole.SECONDARY, CoilRole.EXTRA]:
            verdict = self._call_coil(role, claim)
            result.coil_verdicts.append(verdict)
            icon = {"harmonic_lock": "🔒", "phase_incomplete": "🔄",
                    "dissonance": "⚠️"}[verdict.verdict.value]
            log.info(
                f"  {role.value}: {icon} {verdict.verdict.value} "
                f"(confidence={verdict.confidence:.2f})"
            )

        # ─── PHASE 2: Check for pre-arbitration harmonic lock ───
        if result.is_locked():
            log.info("  ⚡ PRE-ARBITRATION HARMONIC LOCK — all three coils agree!")

        # ─── PHASE 3: Ground arbitrator synthesizes ───
        arb_data = self._call_arbitrator(claim, result.coil_verdicts)

        # Map arbitrator response to result
        try:
            result.final_verdict = VerdictState(
                arb_data.get("final_verdict", "phase_incomplete")
            )
        except ValueError:
            result.final_verdict = VerdictState.PHASE_INCOMPLETE

        result.lock_strength = float(arb_data.get("lock_strength", 0.0))
        result.arbitrator_reasoning = arb_data.get("reasoning", "")
        result.dissenting_coils = [
            CoilRole(c) for c in arb_data.get("dissenting_coils", [])
            if c in [r.value for r in CoilRole]
        ]

        # Final lock check (arbitrator may upgrade/downgrade)
        if result.final_verdict == VerdictState.HARMONIC_LOCK:
            result.harmonic_lock = True

        log.info(f"\n  FINAL VERDICT: {result.final_verdict.value}")
        log.info(f"  Lock strength: {result.lock_strength:.2f}")
        log.info(f"  {result.arbitrator_reasoning}")

        return result
