"""
Main experiment runner.

Usage:
    python -m run_experiment --seed 0
    python -m run_experiment --seeds 0 1 2 --lambdas 0.0 0.001 0.01
    python -m run_experiment --episodes 300 --task rules
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from memory_agent.agent import EpisodeResult, MemoryAgent
from memory_agent.env import StudyExamEnv
from memory_agent.llm import get_llm
from memory_agent.policy import LearnedPolicy, WritePolicy, get_policy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set global seeds for reproducibility."""
    np.random.seed(seed)
    import random
    random.seed(seed)


def _fmt(x: float) -> str:
    return f"{x:.4f}"


# ---------------------------------------------------------------------------
# Train learned policy
# ---------------------------------------------------------------------------

def train_learned_policy(
    env: StudyExamEnv,
    llm,
    *,
    episodes: int = 200,
    lam: float = 0.001,
    top_k: int = 5,
    budget: int | None = None,
    lr: float = 0.05,
    entropy_coef: float = 0.01,
    cost_normaliser: float = 1000.0,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[LearnedPolicy, list[dict]]:
    """
    Train a LearnedPolicy via REINFORCE over multiple episodes.

    Returns the trained policy and a list of per-episode metrics.
    """
    set_seed(seed)
    policy = LearnedPolicy(lr=lr, entropy_coef=entropy_coef)
    agent = MemoryAgent(policy, llm, memory_budget=budget, top_k=top_k,
                        lam=lam, cost_normaliser=cost_normaliser)

    history: list[dict] = []

    for ep in range(episodes):
        ep_seed = seed * 100_000 + ep
        episode_data = env.reset(seed=ep_seed)

        policy.begin_episode()
        result = agent.run_episode(episode_data, deterministic=False)
        train_info = policy.end_episode(result.objective)

        row = {
            "episode": ep,
            "exam_score": result.exam_score,
            "memory_cost": result.memory_cost,
            "memory_items": result.memory_items,
            "objective": result.objective,
            "grad_norm": train_info.get("grad_norm", 0),
            "baseline": train_info.get("baseline", 0),
        }
        history.append(row)

        if verbose and (ep % 50 == 0 or ep == episodes - 1):
            print(
                f"  [train] ep={ep:4d}  acc={result.exam_score:.3f}  "
                f"mem={result.memory_cost:5d}  obj={result.objective:.4f}  "
                f"items={result.memory_items}"
            )

    return policy, history


# ---------------------------------------------------------------------------
# Evaluate a policy
# ---------------------------------------------------------------------------

def evaluate_policy(
    policy: WritePolicy,
    env: StudyExamEnv,
    llm,
    *,
    n_eval: int = 20,
    lam: float = 0.001,
    top_k: int = 5,
    budget: int | None = None,
    cost_normaliser: float = 1000.0,
    seed: int = 0,
) -> dict:
    """
    Evaluate a policy over *n_eval* episodes (deterministic for learned).

    Returns dict with mean ± std metrics.
    """
    agent = MemoryAgent(policy, llm, memory_budget=budget, top_k=top_k,
                        lam=lam, cost_normaliser=cost_normaliser)
    scores, costs, objs, items = [], [], [], []

    for i in range(n_eval):
        ep_seed = seed * 200_000 + 50_000 + i  # different from training seeds
        episode_data = env.reset(seed=ep_seed)
        is_learned = isinstance(policy, LearnedPolicy)
        result = agent.run_episode(episode_data, deterministic=is_learned)
        scores.append(result.exam_score)
        costs.append(result.memory_cost)
        objs.append(result.objective)
        items.append(result.memory_items)

    return {
        "accuracy_mean": float(np.mean(scores)),
        "accuracy_std": float(np.std(scores)),
        "mem_cost_mean": float(np.mean(costs)),
        "mem_cost_std": float(np.std(costs)),
        "objective_mean": float(np.mean(objs)),
        "objective_std": float(np.std(objs)),
        "items_mean": float(np.mean(items)),
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = get_llm(args.llm)
    env = StudyExamEnv(
        task_type=args.task,
        vocab_size=args.vocab_size,
        n_study=args.n_study,
        n_exam=args.n_exam,
        distractor_ratio=args.distractor_ratio,
    )

    methods = [m.strip() for m in args.methods.split(",")]
    lambdas = [float(l) for l in args.lambdas]
    seeds = [int(s) for s in args.seeds]

    all_results: list[dict] = []
    all_curves: list[dict] = []

    for seed in seeds:
        for lam in lambdas:
            print(f"\n{'='*60}")
            print(f"  Seed={seed}  λ={lam}  task={args.task}")
            print(f"{'='*60}")

            for method in methods:
                print(f"\n--- Method: {method} ---")

                if method == "learned":
                    # Train
                    policy, history = train_learned_policy(
                        env, llm,
                        episodes=args.episodes,
                        lam=lam,
                        top_k=args.top_k,
                        budget=args.budget,
                        lr=args.lr,
                        cost_normaliser=args.cost_norm,
                        seed=seed,
                        verbose=True,
                    )
                    # Save learning curve
                    for row in history:
                        row.update({"seed": seed, "lambda": lam, "method": method})
                    all_curves.extend(history)

                    # Save weights
                    wpath = out_dir / f"policy_s{seed}_l{lam}.json"
                    policy.save(wpath)
                else:
                    policy = get_policy(method)

                # Evaluate
                metrics = evaluate_policy(
                    policy, env, llm,
                    n_eval=args.n_eval,
                    lam=lam,
                    top_k=args.top_k,
                    budget=args.budget,
                    cost_normaliser=args.cost_norm,
                    seed=seed,
                )
                metrics.update({
                    "seed": seed,
                    "lambda": lam,
                    "method": method,
                })
                all_results.append(metrics)

                print(
                    f"  acc={metrics['accuracy_mean']:.3f}±{metrics['accuracy_std']:.3f}  "
                    f"cost={metrics['mem_cost_mean']:.0f}±{metrics['mem_cost_std']:.0f}  "
                    f"obj={metrics['objective_mean']:.4f}±{metrics['objective_std']:.4f}  "
                    f"items={metrics['items_mean']:.1f}"
                )

    # ---- Save results ----
    # Metrics CSV
    metrics_path = out_dir / "metrics.csv"
    if all_results:
        keys = list(all_results[0].keys())
        with open(metrics_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_results)
        print(f"\nMetrics saved to {metrics_path}")

    # Learning curves CSV
    if all_curves:
        curve_path = out_dir / "learning_curve.csv"
        keys = list(all_curves[0].keys())
        with open(curve_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_curves)
        print(f"Learning curves saved to {curve_path}")

    # ---- Summary table ----
    print(f"\n{'='*80}")
    print(f"{'Method':<20} {'λ':>8} {'Accuracy':>12} {'MemCost':>12} {'Objective':>14}")
    print(f"{'-'*80}")
    for r in all_results:
        print(
            f"{r['method']:<20} {r['lambda']:>8.4f} "
            f"{r['accuracy_mean']:>6.3f}±{r['accuracy_std']:<5.3f} "
            f"{r['mem_cost_mean']:>6.0f}±{r['mem_cost_std']:<5.0f} "
            f"{r['objective_mean']:>7.4f}±{r['objective_std']:<6.4f}"
        )
    print(f"{'='*80}")

    # Save config
    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps(vars(args), indent=2, default=str))
    print(f"Config saved to {config_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="RL-optimised memory agent: study → exam experiment",
    )
    # Task
    p.add_argument("--task", type=str, default="mapping",
                    choices=["mapping", "rules"],
                    help="Task type")
    p.add_argument("--vocab-size", type=int, default=60)
    p.add_argument("--n-study", type=int, default=40)
    p.add_argument("--n-exam", type=int, default=30)

    # Training
    p.add_argument("--episodes", type=int, default=200,
                    help="Training episodes for learned policy")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--n-eval", type=int, default=20,
                    help="Evaluation episodes per method")
    p.add_argument("--distractor-ratio", type=float, default=0.4,
                    help="Fraction of study items that are distractors")

    # Memory
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--budget", type=int, default=None,
                    help="Hard memory budget (tokens). None = unlimited.")
    p.add_argument("--cost-norm", type=float, default=100.0,
                    help="Normaliser for memory cost in objective")

    # Methods & sweeps
    p.add_argument("--methods", type=str,
                    default="store_all,store_none,heuristic_novelty,learned",
                    help="Comma-separated policy names")
    p.add_argument("--lambdas", nargs="+", type=float,
                    default=[0.0, 0.1, 0.3, 0.5],
                    help="Storage penalty coefficients to sweep")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                    help="Random seeds")

    # LLM
    p.add_argument("--llm", type=str, default="mock",
                    help="LLM backend: mock | openai:gpt-3.5-turbo")

    # Output
    p.add_argument("--output-dir", type=str, default="results",
                    help="Directory for output artifacts")

    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    t0 = time.time()
    run_experiment(args)
    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
