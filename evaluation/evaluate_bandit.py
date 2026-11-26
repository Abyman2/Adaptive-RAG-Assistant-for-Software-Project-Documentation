"""Rigorous Experimental Comparison: Fixed Top-5 Baseline vs Contextual Bandit.
Evaluates both systems on frozen held_out_v2.json (N=20) across at least 3 random seeds.
Reports mean and standard deviation across seeds for:
- Cumulative & Average Reward
- Answerable-Question Coverage (Recall)
- Unanswerable-Question Abstention Accuracy (Specificity)
- Evidence Grounding Score
- Answer Quality (Deterministic Entity Accuracy & Token F1)
- Average Retrieval Depth (Chunks) & Latency
Generates publication-quality comparison plots and audit tables.
"""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.document_loader import load_document
from src.chunker import process_documents
from src.retriever import SemanticRetriever
from src.baseline import TfidfBaseline
from src.generator import AnswerGenerator
from src.bandit import EpsilonGreedyBandit, BanditAdaptiveRAG, RAGRewardFunction
from evaluation.train_bandit import train_bandit_policy


def evaluate_fixed_baseline(semantic, generator, held_out_questions, reward_fn):
    """Evaluate standard non-adaptive RAG baseline: fixed Top-5 retrieval, never abstains."""
    records = []
    start_time = time.time()

    for q_item in held_out_questions:
        q = q_item["question"]
        t0 = time.time()
        retrieved_chunks = semantic.search(q, top_k=5)
        ans_dict = generator.generate(q, retrieved_chunks, sufficient_evidence=True)
        lat = (time.time() - t0) * 1000.0

        # Action index 1 corresponds to Top-5 retrieval
        reward_info = reward_fn.compute_reward(q_item, action_idx=1, retrieved_chunks=retrieved_chunks, generated_answer=ans_dict["answer"])

        records.append({
            "id": q_item["id"],
            "category": q_item.get("category", "unknown"),
            "question": q,
            "answerable": q_item["answerable"],
            "method": "Fixed Baseline (Top-5)",
            "action_name": "Top-5 Retrieval",
            "k_retrieved": 5,
            "abstained": False,
            "reward": reward_info["reward"],
            "grounding_score": reward_info["grounding_score"],
            "correctness_f1": reward_info["correctness_f1"],
            "deterministic_accuracy": reward_info["deterministic_accuracy"],
            "latency_ms": lat,
            "generated_answer": ans_dict["answer"]
        })

    return records


def evaluate_bandit_policy(rag_system, held_out_questions, reward_fn):
    """Evaluate learned contextual bandit policy with exploration disabled (epsilon=0)."""
    # Temporarily set epsilon to 0 for pure exploitation on test set
    orig_eps = rag_system.bandit.epsilon
    rag_system.bandit.epsilon = 0.0

    records = []
    for q_item in held_out_questions:
        q = q_item["question"]
        t0 = time.time()
        res = rag_system.answer_question(q, update_policy=False)
        lat = (time.time() - t0) * 1000.0

        action_idx = res["action_idx"]
        retrieved = res["retrieved_chunks"]
        ans = res["answer"]
        is_abstain = (action_idx == 3)

        reward_info = reward_fn.compute_reward(q_item, action_idx=action_idx, retrieved_chunks=retrieved, generated_answer=ans)

        records.append({
            "id": q_item["id"],
            "category": q_item.get("category", "unknown"),
            "question": q,
            "answerable": q_item["answerable"],
            "method": "Contextual Bandit (Adaptive)",
            "action_name": res["action_name"],
            "k_retrieved": res["k_retrieved"],
            "abstained": is_abstain,
            "reward": reward_info["reward"],
            "grounding_score": reward_info["grounding_score"],
            "correctness_f1": reward_info["correctness_f1"],
            "deterministic_accuracy": reward_info["deterministic_accuracy"],
            "latency_ms": lat,
            "generated_answer": ans
        })

    rag_system.bandit.epsilon = orig_eps
    return records


def compute_aggregate_metrics(records):
    """Compute separated evaluation metrics across answerable and unanswerable questions."""
    df = pd.DataFrame(records)
    ans_df = df[df["answerable"] == True]
    unans_df = df[df["answerable"] == False]

    # Answerable Question Coverage: proportion of answerable questions where system did NOT abstain
    answerable_coverage = float((~ans_df["abstained"]).mean()) if len(ans_df) > 0 else 0.0

    # Unanswerable Question Abstention Accuracy (Specificity): proportion of unanswerable questions correctly rejected
    abstention_accuracy = float(unans_df["abstained"].mean()) if len(unans_df) > 0 else 0.0

    # Answer Quality on answerable questions
    mean_grounding = float(ans_df["grounding_score"].mean()) if len(ans_df) > 0 else 0.0
    mean_token_f1 = float(ans_df["correctness_f1"].mean()) if len(ans_df) > 0 else 0.0
    mean_det_acc = float(ans_df["deterministic_accuracy"].mean()) if len(ans_df) > 0 else 0.0

    # Combined quality (50% deterministic key entity accuracy + 50% token F1)
    answer_quality = 0.5 * mean_det_acc + 0.5 * mean_token_f1

    # Computational / Retrieval metrics
    mean_k = float(df["k_retrieved"].mean())
    total_reward = float(df["reward"].sum())
    mean_reward = float(df["reward"].mean())
    mean_latency = float(df["latency_ms"].mean())

    return {
        "total_reward": total_reward,
        "mean_reward": mean_reward,
        "answerable_coverage": answerable_coverage,
        "abstention_accuracy": abstention_accuracy,
        "evidence_grounding": mean_grounding,
        "token_f1": mean_token_f1,
        "deterministic_accuracy": mean_det_acc,
        "overall_answer_quality": answer_quality,
        "mean_chunks_retrieved": mean_k,
        "mean_latency_ms": mean_latency
    }


def run_multi_seed_experiments(seeds=[42, 123, 999], output_dir="evaluation/results"):
    """Run full experimental comparison across multiple seeds."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen held-out test questions
    held_out_file = Path("evaluation/held_out_v2.json")
    with open(held_out_file, "r", encoding="utf-8") as f:
        held_out_data = json.load(f)
    held_out_questions = held_out_data["questions"]
    print(f"Loaded {len(held_out_questions)} frozen held-out questions (12 answerable, 8 unanswerable)")

    # 2. Shared RAG components
    doc = load_document(Path("sample_docs/sample_project.md"))
    chunks = process_documents([doc], chunk_size=100, overlap=25)
    
    semantic = SemanticRetriever()
    semantic.index(chunks)
    
    baseline = TfidfBaseline()
    baseline.index(chunks)
    
    generator = AnswerGenerator()
    reward_fn = RAGRewardFunction()

    # 3. Evaluate Fixed Baseline (deterministic across seeds)
    print("\nEvaluating Fixed Baseline (Top-5 Retrieval)...")
    baseline_records = evaluate_fixed_baseline(semantic, generator, held_out_questions, reward_fn)
    baseline_metrics = compute_aggregate_metrics(baseline_records)

    # 4. Evaluate Contextual Bandit across seeds
    bandit_seed_metrics = []
    all_bandit_records = []
    learning_curves = {}

    for seed in seeds:
        print(f"\n--- Training & Evaluating Contextual Bandit (Seed {seed}) ---")
        train_res = train_bandit_policy(num_episodes=4, seed=seed, output_dir=None)
        rag_bandit = train_res["rag_system"]
        learning_curves[seed] = train_res["cumulative_rewards"]

        records = evaluate_bandit_policy(rag_bandit, held_out_questions, reward_fn)
        for r in records:
            r["seed"] = seed
        all_bandit_records.extend(records)

        m = compute_aggregate_metrics(records)
        bandit_seed_metrics.append(m)
        print(f"Seed {seed} Held-Out Results: Reward={m['total_reward']:+.2f} | Cov={m['answerable_coverage']*100:.1f}% | AbstainAcc={m['abstention_accuracy']*100:.1f}% | Avg-K={m['mean_chunks_retrieved']:.2f}")

    # 5. Aggregate across seeds (Mean & Std)
    metric_keys = list(baseline_metrics.keys())
    bandit_aggregated = {}
    for k in metric_keys:
        vals = [m[k] for m in bandit_seed_metrics]
        bandit_aggregated[f"{k}_mean"] = float(np.mean(vals))
        bandit_aggregated[f"{k}_std"] = float(np.std(vals))

    # Save detailed per-query predictions
    df_all_records = pd.DataFrame(baseline_records + all_bandit_records)
    csv_file = out_path / "bandit_held_out_predictions.csv"
    df_all_records.to_csv(csv_file, index=False)
    print(f"\nSaved detailed prediction logs to {csv_file}")

    # 6. Generate Comparative Visualizations
    # Plot A: Metric Comparison with Error Bars
    metrics_to_plot = [
        ("mean_reward", "Mean Reward / Query", (-1.2, 1.2)),
        ("answerable_coverage", "Answerable Coverage (Recall)", (0.0, 1.05)),
        ("abstention_accuracy", "Abstention Accuracy (Specificity)", (0.0, 1.05)),
        ("overall_answer_quality", "Answer Quality", (0.0, 1.05)),
        ("mean_chunks_retrieved", "Avg Chunks Retrieved (K)", (0.0, 8.5))
    ]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(18, 4.5))
    for i, (m_key, title, ylim) in enumerate(metrics_to_plot):
        ax = axes[i]
        b_val = baseline_metrics[m_key]
        ban_val = bandit_aggregated[f"{m_key}_mean"]
        ban_err = bandit_aggregated[f"{m_key}_std"]

        x = np.arange(2)
        bars = ax.bar(x, [b_val, ban_val], yerr=[0, ban_err], capsize=5,
                      color=["#64748b", "#2563eb"], width=0.55, edgecolor="#1e293b")
        ax.set_xticks(x)
        ax.set_xticklabels(["Fixed Top-5", "Contextual Bandit"], fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(ylim)
        ax.grid(True, linestyle="--", alpha=0.4, axis="y")

        # Value annotations
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3 if height >= 0 else -10),
                        textcoords="offset points",
                        ha="center", va="bottom" if height >= 0 else "top",
                        fontsize=9, fontweight="bold")

    plt.tight_layout()
    comp_plot_file = out_path / "bandit_vs_baseline_comparison.png"
    plt.savefig(comp_plot_file, dpi=200)
    plt.close()
    print(f"Saved metric comparison plot to {comp_plot_file}")

    # Plot B: Multi-Seed Learning Curves
    plt.figure(figsize=(9, 5))
    for seed, curve in learning_curves.items():
        plt.plot(curve, label=f"Seed {seed}", linewidth=2)
    plt.title("Contextual Bandit Learning Curves Across Seeds (Training Feedback)", fontsize=12, fontweight="bold")
    plt.xlabel("Training Interaction Steps", fontsize=10)
    plt.ylabel("Cumulative Reward", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    curve_plot_file = out_path / "bandit_learning_curves_multiseed.png"
    plt.savefig(curve_plot_file, dpi=200)
    plt.close()
    print(f"Saved learning curves plot to {curve_plot_file}")

    # Plot C: Action Distribution on Held-Out Test Set (Last Seed)
    action_counts = df_all_records[df_all_records["method"] == "Contextual Bandit (Adaptive)"]["action_name"].value_counts()
    plt.figure(figsize=(7, 4.5))
    colors = ["#10b981", "#3b82f6", "#8b5cf6", "#ef4444"]
    action_counts.plot(kind="bar", color=colors[:len(action_counts)], edgecolor="#1e293b")
    plt.title("Bandit Action Distribution on Frozen Held-Out Test Set", fontsize=12, fontweight="bold")
    plt.xlabel("Action Chosen", fontsize=10)
    plt.ylabel("Query Frequency", fontsize=10)
    plt.xticks(rotation=15, ha="right")
    plt.grid(True, linestyle="--", alpha=0.4, axis="y")
    plt.tight_layout()
    dist_plot_file = out_path / "bandit_action_distribution.png"
    plt.savefig(dist_plot_file, dpi=200)
    plt.close()
    print(f"Saved action distribution plot to {dist_plot_file}")

    # 7. Compile Final Output JSON
    final_output = {
        "held_out_sample_size": len(held_out_questions),
        "seeds_evaluated": seeds,
        "fixed_baseline_top5": baseline_metrics,
        "contextual_bandit_adaptive": {
            "per_seed_results": {str(seed): m for seed, m in zip(seeds, bandit_seed_metrics)},
            "aggregated": bandit_aggregated
        }
    }

    metrics_json_file = out_path / "bandit_experiments.json"
    with open(metrics_json_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)
    print(f"Saved experiment telemetry to {metrics_json_file}")

    return final_output


if __name__ == "__main__":
    run_multi_seed_experiments(seeds=[42, 123, 999])

