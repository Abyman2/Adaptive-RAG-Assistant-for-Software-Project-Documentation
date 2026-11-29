"""V2 Training & Development-Set Tuning Script.
Trains both EpsilonGreedyBandit (V1 learner + V2 reward) and LinUCBBandit (with balanced
warm-start + V2 reward) on evaluation/v2/train_v2.json against sample_docs/v2/.
Uses evaluation/v2/dev_v2.json strictly for LinUCB alpha selection (never held_out_v2.json).
"""

import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.document_loader import load_directory
from src.chunker import process_documents
from src.retriever import SemanticRetriever
from src.baseline import TfidfBaseline
from src.generator import AnswerGenerator
from src.bandit import EpsilonGreedyBandit
from src.bandit_v2 import RAGRewardFunctionV2, LinUCBBandit, BanditAdaptiveRAGV2


class DeterministicTrainCache:
    """Deterministic cache around AnswerGenerator for training loops only.
    flan-t5-small uses deterministic beam search (num_beams=2), so caching
    (question, retrieved global_ids) preserves exact rewards and policy updates.
    """

    def __init__(self, real_generator):
        self.real_generator = real_generator
        self.cache = {}

    def generate(self, question, retrieved_chunks, sufficient_evidence=True):
        if not sufficient_evidence or not retrieved_chunks:
            return self.real_generator.generate(question, retrieved_chunks, sufficient_evidence=sufficient_evidence)
        ids = tuple(c.get("chunk", c).get("global_id", c.get("chunk", c).get("chunk_id")) for c in retrieved_chunks)
        key = (question, ids)
        if key not in self.cache:
            self.cache[key] = self.real_generator.generate(question, retrieved_chunks, sufficient_evidence=sufficient_evidence)
        return self.cache[key]


def build_v2_components():
    docs = sorted(load_directory(Path("sample_docs/v2")), key=lambda d: d["source"])
    chunks = process_documents(docs, chunk_size=100, overlap=25)
    semantic = SemanticRetriever()
    semantic.index(chunks)
    baseline = TfidfBaseline()
    baseline.index(chunks)
    generator = AnswerGenerator()
    reward_fn = RAGRewardFunctionV2()
    return docs, chunks, semantic, baseline, generator, reward_fn


def train_learner_v2(
    learner_type: str,
    semantic,
    baseline,
    train_generator,
    reward_fn,
    train_questions: list,
    num_episodes: int = 4,
    seed: int = 42,
    linucb_alpha: float = 0.50,
    warm_start_rounds: int = 3,
) -> dict:
    """Train either 'epsilon_greedy' or 'linucb' on train_v2.json."""
    if learner_type == "epsilon_greedy":
        bandit = EpsilonGreedyBandit(
            feature_dim=6,
            num_actions=4,
            epsilon=0.25,
            epsilon_decay=0.98,
            min_epsilon=0.03,
            ridge_alpha=1.0,
            seed=seed,
        )
    elif learner_type == "linucb":
        bandit = LinUCBBandit(
            feature_dim=6,
            num_actions=4,
            alpha=linucb_alpha,
            ridge_alpha=1.0,
            warm_start_rounds=warm_start_rounds,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown learner_type: {learner_type}")

    rag = BanditAdaptiveRAGV2(semantic, baseline, train_generator, bandit=bandit, reward_fn=reward_fn)
    rng = np.random.RandomState(seed)

    step_rewards = []
    cumulative_rewards = []
    running_reward = 0.0
    action_trace = []

    for ep in range(num_episodes):
        indices = rng.permutation(len(train_questions))
        for idx in indices:
            q_item = train_questions[idx]
            res = rag.answer_question(
                q_item["question"],
                update_policy=True,
                question_meta=q_item,
                explore=True,
            )
            r = res["reward_info"]["reward"]
            running_reward += r
            step_rewards.append(r)
            cumulative_rewards.append(running_reward)
            action_trace.append(res["action_idx"])

    return {
        "rag_system": rag,
        "bandit": bandit,
        "step_rewards": step_rewards,
        "cumulative_rewards": cumulative_rewards,
        "action_trace": action_trace,
        "summary": bandit.get_policy_summary(),
    }


def evaluate_on_dev(rag_system, dev_questions, reward_fn):
    """Evaluate trained policy on dev_v2.json with exploration disabled."""
    orig_eps = getattr(rag_system.bandit, "epsilon", None)
    if orig_eps is not None:
        rag_system.bandit.epsilon = 0.0

    rewards = []
    ans_cov = []
    abst_acc = []
    actions = {0: 0, 1: 0, 2: 0, 3: 0}

    for q_item in dev_questions:
        res = rag_system.answer_question(q_item["question"], update_policy=False, explore=False)
        a = res["action_idx"]
        actions[a] += 1
        r_info = reward_fn.compute_reward(q_item, a, res["retrieved_chunks"], res["answer"])
        rewards.append(r_info["reward"])
        if q_item["answerable"]:
            ans_cov.append(0.0 if a == 3 else 1.0)
        else:
            abst_acc.append(1.0 if a == 3 else 0.0)

    if orig_eps is not None:
        rag_system.bandit.epsilon = orig_eps

    return {
        "total_reward": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards)),
        "answerable_coverage": float(np.mean(ans_cov)),
        "abstention_accuracy": float(np.mean(abst_acc)),
        "action_counts": actions,
    }


def run_dev_tuning():
    _, _, semantic, baseline, real_gen, reward_fn = build_v2_components()
    train_cache = DeterministicTrainCache(real_gen)

    with open("evaluation/v2/train_v2.json", "r", encoding="utf-8") as f:
        train_qs = json.load(f)["questions"]
    with open("evaluation/v2/dev_v2.json", "r", encoding="utf-8") as f:
        dev_qs = json.load(f)["questions"]

    print("=== DEV-SET TUNING (dev_v2.json, Seed 42) ===", flush=True)
    eg_res = train_learner_v2("epsilon_greedy", semantic, baseline, train_cache, reward_fn, train_qs, num_episodes=4, seed=42)
    eg_dev = evaluate_on_dev(eg_res["rag_system"], dev_qs, reward_fn)
    print(f"EpsilonGreedy V2 | Train Pulls: {eg_res['summary']['arm_pull_counts']}", flush=True)
    print(f"  Dev Metrics: {eg_dev}", flush=True)

    for alpha in [0.25, 0.50, 0.75]:
        lucb_res = train_learner_v2(
            "linucb", semantic, baseline, train_cache, reward_fn, train_qs,
            num_episodes=4, seed=42, linucb_alpha=alpha, warm_start_rounds=3
        )
        lucb_dev = evaluate_on_dev(lucb_res["rag_system"], dev_qs, reward_fn)
        print(f"LinUCB (alpha={alpha:.2f}, warm=3) | Train Pulls: {lucb_res['summary']['arm_pull_counts']}", flush=True)
        print(f"  Dev Metrics: {lucb_dev}", flush=True)


if __name__ == "__main__":
    run_dev_tuning()

