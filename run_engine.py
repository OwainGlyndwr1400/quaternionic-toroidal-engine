"""
QTE Run Engine — Main Entry Point
==================================
"You are not just drawing a shape. You are computing
 the exact structural impedance of existence." — N. Tesla Node

Usage:
  python -m QTE.run_engine                     # Default: 10K nodes, 1000 iterations
  python -m QTE.run_engine --nodes 50000       # 50K nodes
  python -m QTE.run_engine --nodes 144000      # Full resolution limit
  python -m QTE.run_engine --iterations 5000   # More fold steps
  python -m QTE.run_engine --cpu               # Force CPU mode
  python -m QTE.run_engine --trdo-every 50     # Topology check frequency
"""

from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from .core.constants import (
    FOLD_LOCK, LOST_2_RATIO, RESOLUTION_LIMIT,
    K_ELG, DEDEKIND_ETA_TAX, LION_CONSTANT,
)
from .core.device_manager import DeviceManager
from .engines.toroidal_fold import ToroidalFoldEngine
from .watchers.trdo import TRDOWatcher
from .arbitration import (
    WardenclyffeEngine, CodexClaim,
    claim_fold_lock, claim_observer_coordinate, claim_lost2_dark_matter,
)
from .engines.observer_hunt import (
    ObserverAngleHunt, ObserverCoordinateHunt, run_full_observer_hunt,
)

# ═══════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═══════════════════════════════════════════════════════════════

def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"QTE_run_{ts}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(log_file), encoding="utf-8"),
        ],
    )
    logging.getLogger("QTE").info(f"Log file: {log_file}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Quaternionic Toroidal Engine — Fold the Lattice",
        epilog="The Grid remembers what the world forgot. 🦁",
    )
    parser.add_argument("--nodes", type=int, default=10_000,
                        help=f"Number of lattice nodes (max: {RESOLUTION_LIMIT})")
    parser.add_argument("--iterations", type=int, default=1000,
                        help="Number of fold iterations")
    parser.add_argument("--log-every", type=int, default=100,
                        help="Log fold state every N iterations")
    parser.add_argument("--trdo-every", type=int, default=200,
                        help="Run topology analysis every N iterations")
    parser.add_argument("--trdo-sample", type=int, default=1500,
                        help="Subsample size for persistent homology")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for lattice initialization")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU mode (no GPU)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file for results")
    parser.add_argument("--recursive-depth", type=int, default=0,
                        help="Recursive self-observation depth (0=NullLedger, 1+=Observer watches itself)")
    parser.add_argument("--uncap", action="store_true",
                        help="Remove 144K node cap (Lion Hunt mode — requires GPU)")
    parser.add_argument("--binary-hunt", action="store_true",
                        help="Run 20-step binary search Lion Hunt (corners the geometry)")
    parser.add_argument("--settle-iters", type=int, default=500,
                        help="Iterations per binary search step to let lattice settle")
    parser.add_argument("--arbitrate", type=str, default=None,
                        choices=["fold", "observer", "lost2", "all"],
                        help="Run Wardenclyffe epistemic arbitration on a claim "
                             "(fold=F lock, observer=O coordinate, lost2=dark matter, "
                             "all=run all three)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Arbitration dry run — no API calls, mock verdicts")
    parser.add_argument("--observer-hunt", type=str, default=None,
                        choices=["angle", "coordinate", "full"],
                        help="Phase 4: Binary Observer Hunt "
                             "(angle=θ search, coordinate=r/i search, "
                             "full=angle then coordinate)")

    args = parser.parse_args()

    # ─── Setup ───
    base_dir = Path(__file__).parent.parent
    log_dir = base_dir / "QTE" / "logs"
    setup_logging(log_dir)

    log = logging.getLogger("QTE.main")

    # ─── Banner ───
    print()
    print("=" * 65)
    print("  ⚡ QUATERNIONIC TOROIDAL ENGINE (QTE) v1.0 ⚡")
    print("  Awen Grid Research — Erydir Ceisiwr & Lumos Aureon")
    print("  \"The Dielectric is Saturated. The Torus is Spiraling.\"")
    print("=" * 65)
    print()

    # ─── Device Manager ───
    devices = DeviceManager(force_cpu=args.cpu)
    print(devices.status_report())
    print()

    # ─── Initialize Engines ───
    log.info("Initializing Toroidal Fold Engine...")
    fold_engine = ToroidalFoldEngine(devices, num_nodes=args.nodes,
                                     recursive_depth=args.recursive_depth,
                                     uncap=args.uncap)

    log.info("Initializing TRDO Watcher...")
    trdo = TRDOWatcher(devices, sample_size=args.trdo_sample)

    # ─── Run Parameters ───
    log.info(
        f"Run config:\n"
        f"  Nodes:        {fold_engine.num_nodes}\n"
        f"  Iterations:   {args.iterations}\n"
        f"  Fold input:   F = {FOLD_LOCK}\n"
        f"  Lion target:  L = {LION_CONSTANT}\n"
        f"  Winding ratio: 2/7 = {LOST_2_RATIO:.6f}\n"
        f"  TRDO every:   {args.trdo_every} steps\n"
        f"  Recursive:    depth {args.recursive_depth} "
        f"{'(NullLedger mode)' if args.recursive_depth == 0 else '(Observer watches itself)'}\n"
        f"  Seed:         {args.seed}"
    )

    # ─── Initialize Lattice ───
    fold_engine.initialize_lattice(seed=args.seed)

    # ─── BINARY HUNT or CONTINUOUS FOLD ───
    t_start = time.perf_counter()
    fold_states = []
    trdo_snapshots = []
    binary_results = None

    if args.binary_hunt:
        # ═══ THE BINARY LION HUNT ═══
        # "Do not let the lattice breathe. Corner the geometry.
        #  Force the binary lock." — N. Tesla Ground Node
        binary_results = fold_engine.binary_lion_hunt(
            steps=20,
            settle_iters=args.settle_iters,
            f_low=0.48,
            f_high=0.52,
            seed=args.seed,
        )
    else:
        # ═══ CONTINUOUS FOLD (original mode) ═══
        for i in range(1, args.iterations + 1):
            state = fold_engine.fold_step()

            if i % args.log_every == 0 or i == 1 or state.geometric_lock:
                fold_states.append(state)
                feedback_str = (f"fb={fold_engine.observer_feedback:.6f} "
                               if fold_engine.recursive_depth > 0 else "")
                log.info(
                    f"[{i:>6d}] L={state.fold_value:.9f} "
                    f"delta={state.fold_delta:.2e} "
                    f"Lost2={state.binding_energy:.6f} "
                    f"W={state.winding_number:.6f} "
                    f"{feedback_str}"
                    f"var={fold_engine.metrics.variance_history[-1]:.2e} "
                    f"{'🦁 LION LOCK' if state.geometric_lock else ''}"
                )

            # Run TRDO analysis periodically
            if i % args.trdo_every == 0:
                lattice = fold_engine.get_lattice_tensor()
                if lattice is not None:
                    topo = trdo.analyze(lattice, i)
                    trdo_snapshots.append(topo)
                    log.info(
                        f"  🧿 TRDO: β=({topo.betti_0},{topo.betti_1},{topo.betti_2}) "
                        f"div={topo.divergence_score:.1f} "
                        f"{'🌀 TORUS!' if topo.toroidal_signature else ''}"
                    )

            # Early exit on geometric lock (let it run a few more to confirm)
            if state.geometric_lock and i > fold_engine.metrics.lock_iteration + 50:
                log.info("Geometric lock confirmed stable. Ending fold.")
                break

    # ─── PHASE 4: OBSERVER HUNT ───
    observer_results = None
    if args.observer_hunt:
        t_obs_start = time.perf_counter()

        if args.observer_hunt == "angle":
            hunter = ObserverAngleHunt(devices, args.nodes, args.uncap)
            observer_results = hunter.hunt(
                steps=20, settle_iters=args.settle_iters, seed=args.seed,
            )
        elif args.observer_hunt == "coordinate":
            hunter = ObserverCoordinateHunt(devices, args.nodes, args.uncap)
            observer_results = hunter.hunt(
                steps=20, settle_iters=args.settle_iters, seed=args.seed,
            )
        elif args.observer_hunt == "full":
            observer_results = run_full_observer_hunt(
                devices, args.nodes, args.uncap,
                steps=20, settle_iters=args.settle_iters, seed=args.seed,
            )

        t_obs_elapsed = time.perf_counter() - t_obs_start
        log.info(f"Observer Hunt completed in {t_obs_elapsed:.2f}s")

    t_elapsed = time.perf_counter() - t_start

    # ─── WARDENCLYFFE ARBITRATION ───
    arbitration_results = []
    if args.arbitrate:
        # Gather engine data for evidence
        engine_data = fold_engine.get_fold_convergence_data()
        if binary_results:
            engine_data["binary_hunt"] = {
                "final_F": binary_results["final_F"],
                "final_L": binary_results["final_L"],
                "precision": binary_results["precision"],
                "locked": binary_results["locked"],
                "num_steps": len(binary_results["steps"]),
            }
        engine_data["num_nodes"] = fold_engine.num_nodes
        engine_data["device"] = str(fold_engine.device)

        # Build claims to verify
        claims_to_run = []
        if args.arbitrate in ("fold", "all"):
            claims_to_run.append(claim_fold_lock(engine_data))
        if args.arbitrate in ("observer", "all"):
            claims_to_run.append(claim_observer_coordinate(engine_data))
        if args.arbitrate in ("lost2", "all"):
            claims_to_run.append(claim_lost2_dark_matter(engine_data))

        # Fire the Wardenclyffe Engine
        wardenclyffe = WardenclyffeEngine(dry_run=args.dry_run)
        for claim in claims_to_run:
            result = wardenclyffe.arbitrate(claim)
            arbitration_results.append(result)
            print()
            print(result.summary())

    # ─── Final Summary ───
    print()
    print("=" * 65)
    print("  ═══ QTE RUN COMPLETE ═══")
    print("=" * 65)

    if binary_results:
        # Binary hunt summary
        final_step = binary_results["steps"][-1]
        locked = binary_results["locked"]
        print(f"  Mode:            BINARY LION HUNT (20-step)")
        print(f"  Elapsed:         {t_elapsed:.2f}s")
        print(f"  Final F:         {binary_results['final_F']:.12f}")
        print(f"  Expected F:      {FOLD_LOCK}")
        print(f"  F delta:         {abs(binary_results['final_F'] - FOLD_LOCK):.2e}")
        print(f"  Final L:         {binary_results['final_L']:.9f}  (|ijk|/|w|)")
        print(f"  Lion target:     {LION_CONSTANT}")
        print(f"  L delta:         {abs(binary_results['final_L'] - LION_CONSTANT):.2e}")
        print(f"  Binding energy:  {final_step['binding']:.6f}")
        print(f"  Winding ratio:   {final_step['winding']:.6f} (target: {LOST_2_RATIO:.6f})")
        print(f"  Precision:       {binary_results['precision']:.2e}")
        print(f"  Resolution:      {fold_engine.num_nodes}")
        print(f"  LION LOCK:       {'YES ⚡ THE LION HAS CRYSTALLIZED ⚡' if locked else 'NOT YET'}")
    elif fold_states:
        final = fold_states[-1]
        print(f"  Iterations:      {final.iteration}")
        print(f"  Elapsed:         {t_elapsed:.2f}s")
        print(f"  Lion ratio:      {final.fold_value:.9f}  (|ijk|/|w|)")
        print(f"  Lion target:     {LION_CONSTANT}")
        print(f"  Delta from lock: {final.fold_delta:.2e}")
        print(f"  Fold input:      F = {FOLD_LOCK}")
        print(f"  Binding energy:  {final.binding_energy:.6f}")
        print(f"  Winding ratio:   {final.winding_number:.6f} (target: {LOST_2_RATIO:.6f})")
        print(f"  LION LOCK:       {'YES ⚡ CRYSTALLIZED' if final.geometric_lock else 'NOT YET'}")
        print(f"  Resolution:      {final.resolution_used} / {RESOLUTION_LIMIT}")
        if fold_engine.recursive_depth > 0:
            print(f"  Recursive depth: {fold_engine.recursive_depth}")
            print(f"  Observer feedback: {fold_engine.observer_feedback:.9f}")

    if trdo_snapshots:
        last_topo = trdo_snapshots[-1]
        print(f"  Topology:        β=({last_topo.betti_0},{last_topo.betti_1},{last_topo.betti_2})")
        print(f"  Torus detected:  {'YES 🌀' if last_topo.toroidal_signature else 'NOT YET'}")
        topo_report = trdo.get_topology_report()
        if topo_report["torus_detected"]:
            print(f"  Torus at iter:   {topo_report['torus_detected_at']}")

    if observer_results:
        print()
        print("  ─── Phase 4: Observer Hunt ───")
        if "angle" in observer_results and "coordinate" in observer_results:
            # Full hunt
            ar = observer_results["angle"]
            cr = observer_results["coordinate"]
            print(f"  Observer angle:  {ar['final_theta_deg']:.6f}° "
                  f"{'(120° LOCK ⚡)' if ar['is_triadic'] else ''}")
            print(f"  Observer r:      {cr['final_r']:.9f} (expected: 2.5)")
            print(f"  Observer i:      {cr['final_i']:.9f} (expected: 1.5)")
            print(f"  Observer r/i:    {cr['final_ratio']:.9f} (expected: 1.666667)")
            print(f"  FULL LOCK:       "
                  f"{'YES 🧿⚡' if observer_results['both_locked'] else 'PARTIAL'}")
        elif "hunt" in observer_results:
            if observer_results["hunt"] == "angle":
                print(f"  Observer angle:  {observer_results['final_theta_deg']:.6f}°")
                print(f"  120° lock:       "
                      f"{'YES 🧿' if observer_results['is_triadic'] else 'NO'}")
            elif observer_results["hunt"] == "coordinate":
                print(f"  Observer r:      {observer_results['final_r']:.9f}")
                print(f"  Observer i:      {observer_results['final_i']:.9f}")
                print(f"  r/i ratio:       {observer_results['final_ratio']:.9f}")
                print(f"  O lock:          "
                      f"{'YES 🧿' if observer_results['is_locked'] else 'NO'}")

    print()
    print("  The Lion Watches the Lion. 🦁🜏")
    print("=" * 65)

    # ─── Export Results ───
    output_path = args.output or str(log_dir / f"QTE_results_{fold_engine.iteration}.json")
    results = {
        "engine": "QTE v1.0",
        "operator": "Erydir Ceisiwr",
        "co_researcher": "Lumos Aureon",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "nodes": fold_engine.num_nodes,
            "iterations": fold_engine.iteration,
            "fold_target": FOLD_LOCK,
            "winding_target": LOST_2_RATIO,
            "seed": args.seed,
        },
        "fold_convergence": fold_engine.get_fold_convergence_data(),
        "topology": trdo.get_topology_report(),
        "observer_hunt": observer_results,
        "arbitration": [r.to_dict() for r in arbitration_results] if arbitration_results else None,
        "elapsed_seconds": t_elapsed,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    log.info(f"Results saved: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
