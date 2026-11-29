"""V2 Multi-Seed Experimental Evaluation:
Compares on frozen evaluation/v2/held_out_v2.json (N=24) across seeds [42, 123, 999]:
1. Fixed Top-5 Baseline (never abstains) + RAGRewardFunctionV2
2. Original EpsilonGreedyBandit + RAGRewardFunctionV2
3. LinUCBBandit (with training-only balanced warm-start) + RAGRewardFunctionV2

Saves machine-readable experiment_config_v2.json (with SHA-256 dataset/corpus hashes),
per-question CSV predictions, aggregate JSON results, and comparison plots.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from evaluation.v2.train_bandit_v2 import (
    build_v2_components,
    DeterministicTrainCache,
    train_learner_v2,
)
from src.bandit_v2 import BanditAdaptiveRAGV2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_fixed_baseline_v2(semantic, generator, held_out_questions, reward_fn):
    records = []
    for q_item in held_out_questions:
        q = q_item["question"]
        t_ret0 = time.perf_counter()
        retrieved = semantic.search(q, top_k=5)
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0

        t_gen0 = time.perf_counter()
        ans_dict = generator.generate(q, retrieved, sufficient_evidence=True)
        gen_ms = (time.perf_counter() - t_gen0) * 1000.0

        r_info = reward_fn.compute_reward(q_item, action_idx=1, retrieved_chunks=retrieved, generated_answer=ans_dict["answer"])
        records.append({
            "id": q_item["id"],
            "category": q_item.get("category", "unknown"),
            "question": q,
            "answerable": q_item["answerable"],
            "method": "Fixed Top-5",
            "seed": "deterministic",
            "action_idx": 1,
            "action_name": "Top-5 Retrieval",
            "k_retrieved": len(retrieved),
            "chunks_included": ans_dict.get("chunks_included", len(retrieved)),
            "prompt_tokens": ans_dict.get("prompt_tokens", 0),
            "abstained": False,
            "reward": r_info["reward"],
            "reward_category": r_info["category"],
            "grounding_score": r_info["grounding_score"],
            "deterministic_accuracy": r_info["deterministic_accuracy"],
            "correctness_f1": r_info["correctness_f1"],
            "answer_quality": r_info["answer_quality"],
            "cost_penalty": r_info["cost_penalty"],
            "retrieval_latency_ms": ret_ms,
            "generation_latency_ms": gen_ms,
            "total_latency_ms": ret_ms + gen_ms,
            "generated_answer": ans_dict["answer"],
        })
    return records


def evaluate_bandit_v2(rag_eval: BanditAdaptiveRAGV2, method_label: str, seed: int, held_out_questions: list, reward_fn):
    orig_eps = getattr(rag_eval.bandit, "epsilon", None)
    if orig_eps is not None:
        rag_eval.bandit.epsilon = 0.0

    records = []
    for q_item in held_out_questions:
        q = q_item["question"]
        res = rag_eval.answer_question(q, update_policy=False, explore=False)
        action_idx = res["action_idx"]
        retrieved = res["retrieved_chunks"]
        ans = res["answer"]
        r_info = reward_fn.compute_reward(q_item, action_idx=action_idx, retrieved_chunks=retrieved, generated_answer=ans)

        records.append({
            "id": q_item["id"],
            "category": q_item.get("category", "unknown"),
            "question": q,
            "answerable": q_item["answerable"],
            "method": method_label,
            "seed": str(seed),
            "action_idx": action_idx,
            "action_name": res["action_name"],
            "k_retrieved": res["k_retrieved"],
            "chunks_included": res.get("chunks_included", res["k_retrieved"]),
            "prompt_tokens": res.get("prompt_tokens", 0),
            "abstained": (action_idx == 3),
            "reward": r_info["reward"],
            "reward_category": r_info["category"],
            "grounding_score": r_info["grounding_score"],
            "deterministic_accuracy": r_info["deterministic_accuracy"],
            "correctness_f1": r_info["correctness_f1"],
            "answer_quality": r_info["answer_quality"],
            "cost_penalty": r_info["cost_penalty"],
            "retrieval_latency_ms": res["retrieval_latency_ms"],
            "generation_latency_ms": res["generation_latency_ms"],
            "total_latency_ms": res["total_latency_ms"],
            "generated_answer": ans,
        })

    if orig_eps is not None:
        rag_eval.bandit.epsilon = orig_eps
    return records


def compute_v2_metrics(records: list) -> dict:
    df = pd.DataFrame(records)
    ans_df = df[df["answerable"] == True]
    unans_df = df[df["answerable"] == False]
    answered_df = df[df["abstained"] == False]
    answered_ans_df = ans_df[ans_df["abstained"] == False]

    answerable_coverage = float((~ans_df["abstained"]).mean()) if len(ans_df) else 0.0
    abstention_accuracy = float(unans_df["abstained"].mean()) if len(unans_df) else 0.0

    # Grounding & quality conditioned on answered queries (never conflated with abstention)
    evidence_grounding_answered = float(answered_ans_df["grounding_score"].mean()) if len(answered_ans_df) else 0.0
    det_acc_answered = float(answered_ans_df["deterministic_accuracy"].mean()) if len(answered_ans_df) else 0.0
    token_f1_answered = float(answered_ans_df["correctness_f1"].mean()) if len(answered_ans_df) else 0.0

    # Overall answerable quality (penalizes abstention as 0)
    det_acc_all_ans = float(ans_df["deterministic_accuracy"].mean()) if len(ans_df) else 0.0
    token_f1_all_ans = float(ans_df["correctness_f1"].mean()) if len(ans_df) else 0.0

    # Unsupported answer rate among ALL answered queries (grounding_failure or hallucination_false_positive)
    unsupported_mask = answered_df["reward_category"].isin(["grounding_failure", "hallucination_false_positive"])
    unsupported_answer_rate = float(unsupported_mask.mean()) if len(answered_df) else 0.0

    action_counts = df["action_name"].value_counts().to_dict()

    return {
        "total_reward": float(df["reward"].sum()),
        "mean_reward": float(df["reward"].mean()),
        "answerable_coverage": answerable_coverage,
        "abstention_accuracy": abstention_accuracy,
        "evidence_grounding_answered": evidence_grounding_answered,
        "deterministic_accuracy_answered": det_acc_answered,
        "token_f1_answered": token_f1_answered,
        "deterministic_accuracy_overall": det_acc_all_ans,
        "token_f1_overall": token_f1_all_ans,
        "unsupported_answer_rate": unsupported_answer_rate,
        "mean_chunks_retrieved": float(df["k_retrieved"].mean()),
        "mean_chunks_included": float(df["chunks_included"].mean()) if "chunks_included" in df.columns else float(df["k_retrieved"].mean()),
        "mean_cost_penalty": float(df["cost_penalty"].mean()),
        "mean_retrieval_latency_ms": float(df["retrieval_latency_ms"].mean()),
        "mean_generation_latency_ms": float(df["generation_latency_ms"].mean()),
        "mean_total_latency_ms": float(df["total_latency_ms"].mean()),
        "action_counts": action_counts,
    }


def aggregate_seed_metrics(seed_metrics: list) -> dict:
    numeric_keys = [k for k in seed_metrics[0].keys() if k != "action_counts"]
    agg = {}
    for k in numeric_keys:
        vals = [m[k] for m in seed_metrics]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    return agg


def run_v2_evaluation(linucb_alpha: float = 0.50, warm_start_rounds: int = 3, seeds=None, output_dir: str = "evaluation/results/v2"):
    if seeds is None:
        seeds = [42, 123, 999]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs, chunks, semantic, baseline, real_gen, reward_fn = build_v2_components()
    train_cache = DeterministicTrainCache(real_gen)

    train_path = Path("evaluation/v2/train_v2.json")
    dev_path = Path("evaluation/v2/dev_v2.json")
    held_path = Path("evaluation/v2/held_out_v2.json")

    with open(train_path, "r", encoding="utf-8") as f:
        train_qs = json.load(f)["questions"]
    with open(held_path, "r", encoding="utf-8") as f:
        held_qs = json.load(f)["questions"]

    # Freeze & record machine-readable experiment configuration
    corpus_hashes = {p.name: sha256_file(p) for p in sorted(Path("sample_docs/v2").glob("*.md"))}
    config = {
        "experiment_version": "2.0-campusdesk",
        "datasets": {
            "train": {"path": str(train_path), "sha256": sha256_file(train_path), "count": len(train_qs)},
            "dev": {"path": str(dev_path), "sha256": sha256_file(dev_path)},
            "held_out": {"path": str(held_path), "sha256": sha256_file(held_path), "count": len(held_qs), "frozen": True},
        },
        "corpus": {"dir": "sample_docs/v2", "file_hashes": corpus_hashes, "num_chunks": len(chunks)},
        "models": {"embedder": semantic.model_name, "generator": real_gen.model_name},
        "retrieval_settings": {"chunk_size": 100, "overlap": 25, "k_actions": [3, 5, 8, 0]},
        "reward_parameters": {
            "cost_weight": reward_fn.cost_weight,
            "correct_abstention_reward": reward_fn.correct_abstention_reward,
            "hallucination_penalty": reward_fn.hallucination_penalty,
            "false_abstention_penalty": reward_fn.false_abstention_penalty,
            "grounding_failure_penalty": reward_fn.grounding_failure_penalty,
            "zero_quality_penalty": reward_fn.zero_quality_penalty,
            "min_quality_threshold": reward_fn.min_quality_threshold,
        },
        "learner_parameters": {
            "epsilon_greedy": {"epsilon": 0.25, "epsilon_decay": 0.98, "min_epsilon": 0.03, "ridge_alpha": 1.0},
            "linucb": {"alpha": linucb_alpha, "ridge_alpha": 1.0, "warm_start_rounds": warm_start_rounds},
            "num_episodes": 4,
        },
        "seeds": seeds,
        "evaluation_settings": {"explore": False, "update_policy": False},
    }
    with open(out_dir / "experiment_config_v2.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # 1. Fixed Top-5 Baseline
    print("Evaluating Fixed Top-5 Baseline on V2 held-out...", flush=True)
    base_records = evaluate_fixed_baseline_v2(semantic, real_gen, held_qs, reward_fn)
    base_metrics = compute_v2_metrics(base_records)

    # 2. Epsilon-Greedy V2 and LinUCB V2 across seeds
    all_records = list(base_records)
    results_by_method = {}
    learning_curves = {"Epsilon-Greedy V2": {}, "LinUCB V2": {}}

    for learner_key, method_label in [("epsilon_greedy", "Epsilon-Greedy V2"), ("linucb", "LinUCB V2")]:
        seed_metrics = []
        training_summaries = {}
        for seed in seeds:
            print(f"Training & Evaluating {method_label} (Seed {seed})...", flush=True)
            tr = train_learner_v2(
                learner_key, semantic, baseline, train_cache, reward_fn, train_qs,
                num_episodes=4, seed=seed, linucb_alpha=linucb_alpha, warm_start_rounds=warm_start_rounds,
            )
            learning_curves[method_label][seed] = tr["cumulative_rewards"]
            training_summaries[str(seed)] = tr["summary"]

            # Use live uncached real_gen for authentic held-out latency measurement
            eval_rag = BanditAdaptiveRAGV2(semantic, baseline, real_gen, bandit=tr["bandit"], reward_fn=reward_fn)
            recs = evaluate_bandit_v2(eval_rag, method_label, seed, held_qs, reward_fn)
            all_records.extend(recs)
            m = compute_v2_metrics(recs)
            seed_metrics.append(m)
            print(
                f"  Seed {seed}: Reward={m['total_reward']:+.2f} | Cov={m['answerable_coverage']*100:.1f}% "
                f"| Abst={m['abstention_accuracy']*100:.1f}% | Unsupp={m['unsupported_answer_rate']*100:.1f}% "
                f"| AvgK={m['mean_chunks_retrieved']:.2f} | Actions={m['action_counts']}",
                flush=True,
            )

        results_by_method[learner_key] = {
            "method_label": method_label,
            "per_seed": {str(s): m for s, m in zip(seeds, seed_metrics)},
            "training_summaries": training_summaries,
            "aggregated": aggregate_seed_metrics(seed_metrics),
        }

    # Save per-question predictions
    df_all = pd.DataFrame(all_records)
    df_all.to_csv(out_dir / "bandit_v2_held_out_predictions.csv", index=False)

    # Save aggregate JSON
    output_json = {
        "held_out_sample_size": len(held_qs),
        "seeds": seeds,
        "fixed_top5": base_metrics,
        "epsilon_greedy_v2": results_by_method["epsilon_greedy"],
        "linucb_v2": results_by_method["linucb"],
    }
    with open(out_dir / "bandit_v2_experiments.json", "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=2)

    # Plots
    _generate_v2_plots(out_dir, base_metrics, results_by_method, learning_curves, df_all)
    print(f"\nSaved all V2 artifacts to {out_dir}", flush=True)


def _generate_v2_plots(out_dir: Path, base_m: dict, res_methods: dict, curves: dict, df_all: pd.DataFrame):
    # 1. Comparison bar chart
    metrics = [
        ("mean_reward", "Mean Reward / Query", (-0.5, 1.2)),
        ("answerable_coverage", "Answerable Coverage", (0.0, 1.05)),
        ("abstention_accuracy", "Abstention Accuracy", (0.0, 1.05)),
        ("evidence_grounding_answered", "Grounding (Answered)", (0.0, 1.05)),
        ("unsupported_answer_rate", "Unsupported Rate", (0.0, 1.05)),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(20, 4.5))
    labels = ["Fixed Top-5", "ε-Greedy V2", "LinUCB V2"]
    colors = ["#64748b", "#f59e0b", "#2563eb"]

    for i, (key, title, ylim) in enumerate(metrics):
        ax = axes[i]
        vals = [
            base_m[key],
            res_methods["epsilon_greedy"]["aggregated"][f"{key}_mean"],
            res_methods["linucb"]["aggregated"][f"{key}_mean"],
        ]
        errs = [
            0.0,
            res_methods["epsilon_greedy"]["aggregated"][f"{key}_std"],
            res_methods["linucb"]["aggregated"][f"{key}_std"],
        ]
        bars = ax.bar(np.arange(3), vals, yerr=errs, capsize=4, color=colors, width=0.6, edgecolor="#1e293b")
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(labels, fontsize=8, fontweight="bold")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(ylim)
        ax.grid(True, linestyle="--", alpha=0.4, axis="y")
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3 if h >= 0 else -10), textcoords="offset points",
                        ha="center", va="bottom" if h >= 0 else "top", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "bandit_v2_comparison.png", dpi=200)
    plt.close()

    # 2. Learning curves
    plt.figure(figsize=(10, 5))
    for label, seed_dict in curves.items():
        ls = "--" if "Epsilon" in label else "-"
        for seed, c in seed_dict.items():
            plt.plot(c, linestyle=ls, linewidth=1.8, label=f"{label} (Seed {seed})")
    plt.title("V2 Training Cumulative Reward Curves (train_v2.json)", fontsize=12, fontweight="bold")
    plt.xlabel("Training Steps")
    plt.ylabel("Cumulative Reward")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "bandit_v2_learning_curves.png", dpi=200)
    plt.close()

    # 3. Action distribution on held_out_v2
    sub = df_all[df_all["method"].isin(["Epsilon-Greedy V2", "LinUCB V2"])]
    ct = pd.crosstab(sub["method"], sub["action_name"])
    ct.plot(kind="bar", figsize=(8, 4.5), edgecolor="#1e293b")
    plt.title("Held-Out Action Distribution Across All 3 Seeds (V2)", fontsize=12, fontweight="bold")
    plt.ylabel("Total Selections (3 seeds x 24 queries)")
    plt.xticks(rotation=0)
    plt.grid(True, linestyle="--", alpha=0.4, axis="y")
    plt.tight_layout()
    plt.savefig(out_dir / "bandit_v2_action_distribution.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="evaluation/results/v2_corrected")
    args = parser.parse_args()
    run_v2_evaluation(linucb_alpha=1.50, warm_start_rounds=6, seeds=[42, 123, 999], output_dir=args.output_dir)

