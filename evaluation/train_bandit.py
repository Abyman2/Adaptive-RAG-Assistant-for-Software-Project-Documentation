"""Offline Training Script for Contextual Bandit.
Trains the EpsilonGreedyBandit policy using simulated feedback from train_bandit.json.
Generates learning curves and saves policy checkpoints.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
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


def train_bandit_policy(num_episodes=5, seed=42, output_dir=None):
    """Train the contextual bandit over multiple passes of the training dataset.
    
    Args:
        num_episodes: Number of times to cycle through the training dataset.
        seed: Random seed for reproducibility.
        output_dir: Directory to save plots and policy telemetry.
        
    Returns:
        dict containing trained bandit, training log, and summary statistics.
    """
    print(f"\n=======================================================")
    print(f"  Training Contextual Bandit Policy (Seed: {seed})")
    print(f"=======================================================")

    # 1. Load documentation & index
    doc = load_document(Path("sample_docs/sample_project.md"))
    chunks = process_documents([doc], chunk_size=100, overlap=25)
    
    semantic = SemanticRetriever()
    semantic.index(chunks)
    
    baseline = TfidfBaseline()
    baseline.index(chunks)
    
    generator = AnswerGenerator()

    # 2. Load training dataset
    train_file = Path("evaluation/train_bandit.json")
    with open(train_file, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    train_questions = train_data["questions"]
    print(f"Loaded {len(train_questions)} training questions from {train_file.name}")

    # 3. Initialize Bandit
    bandit = EpsilonGreedyBandit(
        feature_dim=6,
        num_actions=4,
        epsilon=0.25,
        epsilon_decay=0.98,
        min_epsilon=0.03,
        ridge_alpha=1.0,
        seed=seed
    )
    rag_system = BanditAdaptiveRAG(semantic, baseline, generator, bandit=bandit)

    # 4. Training loop
    rng = np.random.RandomState(seed)
    step_rewards = []
    cumulative_rewards = []
    running_reward = 0.0
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    epsilons = []

    total_steps = num_episodes * len(train_questions)
    print(f"Running {num_episodes} passes ({total_steps} total learning iterations)...")

    for ep in range(num_episodes):
        # Shuffle training questions per episode to prevent order bias
        indices = rng.permutation(len(train_questions))
        for idx in indices:
            q_item = train_questions[idx]
            query = q_item["question"]
            
            # Execute step with policy update
            step_result = rag_system.answer_question(query, update_policy=True, question_meta=q_item)
            reward = step_result["reward_info"]["reward"]
            action = step_result["action_idx"]

            action_counts[action] += 1
            running_reward += reward
            step_rewards.append(reward)
            cumulative_rewards.append(running_reward)
            epsilons.append(bandit.epsilon)

        avg_ep_reward = np.mean(step_rewards[-len(train_questions):])
        print(f"  Episode {ep+1}/{num_episodes} | Avg Step Reward: {avg_ep_reward:+.3f} | Current Epsilon: {bandit.epsilon:.3f}")

    print("\n--- Training Completed ---")
    summary = bandit.get_policy_summary()
    print("Action Selection Distribution:")
    for a_name, count in summary["arm_pull_counts"].items():
        print(f"  {a_name}: {count} ({count/total_steps*100:.1f}%)")

    # 5. Save visualizations if output_dir provided
    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Cumulative & Smoothed Reward
        window = max(5, len(step_rewards) // 10)
        smoothed = np.convolve(step_rewards, np.ones(window)/window, mode="valid")
        ax1.plot(cumulative_rewards, color="#2563eb", label="Cumulative Reward")
        ax1.set_title(f"Cumulative Reward Progression (Seed {seed})", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Training Steps")
        ax1.set_ylabel("Cumulative Reward")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend()

        # Plot 2: Exploration Decay & Action breakdown
        ax2.plot(epsilons, color="#f59e0b", label="Exploration Rate (ε)")
        ax2.set_title("Exploration Schedule (ε-decay)", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Training Steps")
        ax2.set_ylabel("Epsilon (ε)")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend()

        plt.tight_layout()
        plot_file = out_path / f"bandit_training_seed_{seed}.png"
        plt.savefig(plot_file, dpi=200)
        plt.close()
        print(f"Saved training plot to {plot_file}")

    return {
        "rag_system": rag_system,
        "bandit": bandit,
        "step_rewards": step_rewards,
        "cumulative_rewards": cumulative_rewards,
        "summary": summary
    }


if __name__ == "__main__":
    train_bandit_policy(num_episodes=4, seed=42, output_dir="evaluation/results")

