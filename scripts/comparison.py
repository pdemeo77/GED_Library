"""CLI-driven, resumable GED solver comparison benchmark (NEXT_STEPS 6.1).

One block = solver x dataset. Each successful block writes its own JSON
file under --out-dir (default ``results/blocks``); blocks whose file
already exists are SKIPPED, so an interrupted run resumes where it
stopped. A failing block writes nothing and is retried on the next run.

After the run, every existing block file for the requested datasets is
aggregated into a summary table and ``results/comparison.json``.

Usage:
    python scripts/comparison.py --dataset AIDS IMDB Linux --epochs 20
    python scripts/comparison.py --dataset AIDS --solvers HED,BP --force
    python scripts/comparison.py --dataset IMDB --epochs 20 --device cpu
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ged_lib import (
    load_dataset,
    set_seed,
    evaluate_solver,
    HungarianSolver,
    BPSolver,
    HEDSolver,
    SDTEDSolver,
    FORISolver,
    AppBMaoSolver,
    GEDGWSolver,
    GEDIOTSolver,
    GedGNNSolver,
    SimGNNSolver,
    TaGSimSolver,
    GPNSolver,
    EGSCSolver,
    GREEDSolver,
    GEDGNNFullSolver,
    GraspSolver,
    GraphEdXSolver,
    GelatoSolver,
    DiffGEDSolver,
)
from ged_lib.solvers.neural.data_adapter import get_num_labels, get_label_map
from ged_lib.solvers.neural.trainer import GEDTrainer

try:
    from ged_lib import GEDSFSolver
except ImportError:
    GEDSFSolver = None

try:
    from ged_lib import FGWAlignSolver
except ImportError:
    FGWAlignSolver = None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", nargs="+", default=["AIDS"], choices=["AIDS", "IMDB", "Linux"])
    p.add_argument("--epochs", type=int, default=20, help="neural training epochs")
    p.add_argument("--test-pairs", type=int, default=2000)
    p.add_argument("--sf-pairs", type=int, default=10000, help="GED-SF training pairs")
    p.add_argument("--max-train-pairs", type=int, default=5000, help="trainer pair cap")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--solvers",
        default=None,
        help="comma-separated solver names to run (default: all). "
        "Unknown names are reported and ignored.",
    )
    p.add_argument("--out-dir", default=None, help="block JSON dir (default results/blocks)")
    p.add_argument("--force", action="store_true", help="re-run blocks whose file exists")
    p.add_argument("--gelato-k", type=int, default=32, help="Gelato ensemble size")
    return p.parse_args(argv)


def build_train_test_pairs(graphs, gt, max_test_pairs, seed):
    """Split ground truth into train/test pairs by graph ID (80/20)."""
    gt_dict = {}
    for id1, id2, ged in gt:
        gt_dict[(min(id1, id2), max(id1, id2))] = ged

    graph_ids = sorted(graphs.keys())
    split = int(len(graph_ids) * 0.8)
    train_ids = set(graph_ids[:split])
    test_ids = set(graph_ids[split:])

    rng = np.random.RandomState(seed)
    train_pairs = [t for t in gt_dict.items() if t[0][0] in train_ids and t[0][1] in train_ids]
    train_pairs = [(a, b, g) for (a, b), g in train_pairs]
    test_pairs = [t for t in gt_dict.items() if t[0][0] in test_ids and t[0][1] in test_ids]
    test_pairs = [(a, b, g) for (a, b), g in test_pairs]

    rng.shuffle(train_pairs)
    rng.shuffle(test_pairs)
    return train_pairs, test_pairs[:max_test_pairs]


def run_evaluation(solver, graphs, test_pairs, dataset_name):
    """evaluate_solver metrics + Acc@1 and throughput."""
    result = evaluate_solver(solver, graphs, test_pairs, dataset_name=dataset_name)
    if result.n_pairs == 0:
        return None
    errors = np.abs(result.predicted - result.true_values)
    return {
        "n_pairs": result.n_pairs,
        "mae": result.mae,
        "mse": result.mse,
        "rmse": result.rmse,
        "accuracy": float(np.mean(errors <= 1.0)),
        "spearman_rho": result.spearman_r,
        "kendall_tau": result.kendall_tau,
        "pairs_per_sec": (
            float(result.n_pairs / result.times.sum()) if result.times.sum() > 0 else 0.0
        ),
        "mean_time_ms": float(result.mean_time_s * 1000),
        "error_rate": result.error_rate,
    }


def solver_defs(args, num_labels, max_nodes, label_map):
    """name -> (kind, factory). kind in {classical, neural, sf}."""

    def neural(factory):
        return "neural", factory

    defs = {
        # --- classical / OT (no training) ---
        "Hungarian": ("classical", lambda: HungarianSolver()),
        "BP": ("classical", lambda: BPSolver()),
        "HED": ("classical", lambda: HEDSolver()),
        "SDTED": ("classical", lambda: SDTEDSolver()),
        "AppBMao": ("classical", lambda: AppBMaoSolver()),
        "GED-GW": ("classical", lambda: GEDGWSolver()),
        "FORI-exact": ("classical", lambda: FORISolver()),
        # --- neural (GEDTrainer) ---
        "GEDIOT": neural(
            lambda: GEDIOTSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "GedGNN": neural(
            lambda: GedGNNSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "SimGNN": neural(
            lambda: SimGNNSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "TaGSim": neural(
            lambda: TaGSimSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "GPN": neural(
            lambda: GPNSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "EGSC": neural(
            lambda: EGSCSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "GREED": neural(
            lambda: GREEDSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "GedGNN-Full": neural(
            lambda: GEDGNNFullSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "Grasp": neural(
            lambda: GraspSolver(num_labels=num_labels, device=args.device, target_mode="exp")
        ),
        "GraphEdX": neural(
            lambda: GraphEdXSolver(
                num_labels=num_labels, max_node_set_size=max(20, max_nodes), device=args.device
            )
        ),
        "Gelato": neural(
            lambda: GelatoSolver(k=args.gelato_k, label_map=label_map, device=args.device)
        ),
        "DiffGED": neural(
            lambda: DiffGEDSolver(num_labels=num_labels, label_map=label_map, device=args.device)
        ),
    }
    if FGWAlignSolver is not None:
        defs["FGWAlign-Fast"] = (
            "classical",
            lambda: FGWAlignSolver(dataset_name="AIDS", patience=15, topk=5),
        )
        defs["FGWAlign-Light"] = (
            "classical",
            lambda: FGWAlignSolver(dataset_name="AIDS", patience=1, topk=1, light=True),
        )
    if GEDSFSolver is not None:
        defs["GED-SF-Linear"] = ("sf", lambda: GEDSFSolver(formulation="linear", device=args.device))
        defs["GED-SF-Quadratic"] = (
            "sf",
            lambda: GEDSFSolver(formulation="quadratic", device=args.device),
        )
    return defs


def run_block(name, kind, factory, ctx, args, out_dir):
    """Train/fit + evaluate one solver x dataset block; write JSON on success."""
    path = out_dir / f"{ctx['dataset']}__{name}.json"
    if path.exists() and not args.force:
        print(f"[skip] {path.name} (exists)")
        return None

    print(f"\n{'=' * 60}\n[block] {ctx['dataset']} / {name} ({kind})")
    t0 = time.time()
    try:
        solver = factory()
        if kind == "neural":
            trainer = GEDTrainer(
                model=solver,
                dataset_name=ctx["dataset"],
                num_epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                save_dir=str(out_dir / "ckpts"),
                device=args.device,
                max_pairs=args.max_train_pairs,
            )
            trainer.train()
        elif kind == "sf":
            solver.fit(ctx["graphs"], ctx["train_pairs"][: args.sf_pairs])

        metrics = run_evaluation(solver, ctx["graphs"], ctx["test_pairs"], ctx["dataset"])
        if metrics is None:
            raise RuntimeError("no test pairs evaluated")
    except Exception as e:  # noqa: BLE001 — a block failure must not kill the run
        print(f"[FAIL] {ctx['dataset']}/{name}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=2)
        return None

    block = {
        "dataset": ctx["dataset"],
        "solver": name,
        "kind": kind,
        "epochs": args.epochs if kind == "neural" else 0,
        "seed": args.seed,
        "test_pairs": metrics["n_pairs"],
        "metrics": metrics,
        "wall_seconds": round(time.time() - t0, 1),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(block, fh, indent=2)
    m = metrics
    print(
        f"[done] {name}: MAE={m['mae']:.2f} Acc={m['accuracy']:.4f} "
        f"rho={m['spearman_rho']:.4f} pairs/s={m['pairs_per_sec']:.1f} "
        f"({block['wall_seconds']}s)"
    )
    return block


def summarize(out_dir, datasets):
    """Aggregate every existing block file for the datasets into a table."""
    rows = []
    for path in sorted(out_dir.glob("*.json")):
        with open(path, encoding="utf-8") as fh:
            block = json.load(fh)
        if block.get("dataset") in datasets and "metrics" in block:
            rows.append(block)

    for dataset in datasets:
        ds_rows = sorted(
            (r for r in rows if r["dataset"] == dataset), key=lambda r: r["metrics"]["mae"]
        )
        if not ds_rows:
            continue
        print(f"\n{'=' * 100}\nSUMMARY — {dataset} ({len(ds_rows)} blocks)\n{'=' * 100}")
        print(
            f"{'Method':<15} {'MAE':>8} {'MSE':>8} {'Acc@1':>8} {'Spearman':>10} "
            f"{'Kendall':>10} {'pairs/s':>10} {'ms/pair':>10} {'epochs':>7}"
        )
        print("-" * 100)
        for r in ds_rows:
            m = r["metrics"]
            print(
                f"{r['solver']:<15} {m['mae']:>8.2f} {m['mse']:>8.2f} {m['accuracy']:>8.4f} "
                f"{m['spearman_rho']:>10.4f} {m['kendall_tau']:>10.4f} "
                f"{m['pairs_per_sec']:>10.1f} {m['mean_time_ms']:>10.2f} {r['epochs']:>7}"
            )
    return rows


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir) if args.out_dir else repo_root / "results" / "blocks"
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = {s.strip() for s in args.solvers.split(",")} if args.solvers else None

    for dataset in args.dataset:
        print(f"\n{'#' * 70}\n# DATASET {dataset} (epochs={args.epochs}, "
              f"test-pairs={args.test_pairs}, seed={args.seed}, device={args.device})\n{'#' * 70}")
        graphs, gt = load_dataset(dataset)
        num_labels = get_num_labels(graphs, dataset)
        label_map = get_label_map(dataset)
        max_nodes = max(g.number_of_nodes() for g in graphs.values())
        train_pairs, test_pairs = build_train_test_pairs(graphs, gt, args.test_pairs, args.seed)
        print(
            f"Graphs: {len(graphs)} (max {max_nodes} nodes), labels: {num_labels}, "
            f"train pairs: {len(train_pairs)}, test pairs: {len(test_pairs)}"
        )
        ctx = {
            "dataset": dataset,
            "graphs": graphs,
            "train_pairs": train_pairs,
            "test_pairs": test_pairs,
        }

        defs = solver_defs(args, num_labels, max_nodes, label_map)
        if wanted is not None:
            unknown = wanted - set(defs)
            if unknown:
                print(f"[warn] unknown solver names ignored: {sorted(unknown)}")

        for name, (kind, factory) in defs.items():
            if wanted is not None and name not in wanted:
                continue
            run_block(name, kind, factory, ctx, args, out_dir)

    rows = summarize(out_dir, set(args.dataset))
    agg_path = repo_root / "results" / "comparison.json"
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(agg_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "datasets": args.dataset,
                "epochs": args.epochs,
                "seed": args.seed,
                "blocks": rows,
            },
            fh,
            indent=2,
        )
    print(f"\nAggregate saved to {agg_path} ({len(rows)} blocks)")


if __name__ == "__main__":
    main()
