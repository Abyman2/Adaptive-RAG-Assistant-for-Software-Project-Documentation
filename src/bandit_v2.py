"""Contextual Bandit V2 Module for Adaptive RAG.
Preserves V1 (src/bandit.py) untouched while introducing:
1. normalize_markdown_text: Consistent Markdown normalization for answers and gold evidence.
2. RAGRewardFunctionV2: Quality-gated, cheat-resistant reward function that prevents
   zero-quality grounding exploits and excessive abstention.
"""

import re
import time
import numpy as np
from src.bandit import ContextFeatureExtractor


def normalize_markdown_text(text: str) -> str:
    """Normalize inline Markdown formatting (backticks, bold/italic asterisks) and whitespace
    without stripping underscores or punctuation inside code identifiers.
    """
    if not text:
        return ""
    cleaned = text.replace("`", "")
    cleaned = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


class RAGRewardFunctionV2:
    """Version 2 multi-component, cheat-resistant reward function.

    Parameter Rationale:
    - cost_weight (0.08): Modest retrieval depth penalty c(K) = 0.08 * (K / 8), giving
      c(3)=0.03, c(5)=0.05, c(8)=0.08. Strictly prefers minimal sufficient K without
      ever incentivizing evidence sacrifice.
    - correct_abstention_reward (+0.75): Rewards true-negative abstention on unanswerable
      queries without making Abstain dominate uncertain answerable queries.
    - hallucination_penalty (-1.00): Penalizes retrieving & generating on unanswerable
      queries (-1.00 - c(K)), deterring out-of-domain hallucination.
    - false_abstention_penalty (-0.85): Penalizes refusing answerable queries, ensuring
      blanket abstention yields negative expected reward and discouraging cowardice.
    - grounding_failure_penalty (-0.75): Penalizes generating when gold evidence is absent
      from retrieved chunks (G == 0.0).
    - zero_quality_penalty (-0.30): Penalizes blank, vacuous, or wrong answers (Q < 0.05)
      even when retrieved chunks contain gold evidence (G > 0.0), preventing the
      zero-quality grounding exploit observed in V1.
    - Quality-scaled grounding bonus: R = 1.25 * Q + 0.35 * (Q * G) - c(K) for grounded,
      non-vacuous answers (Q >= 0.05), ensuring grounding amplifies genuine answer quality.
    """

    def __init__(
        self,
        cost_weight: float = 0.08,
        correct_abstention_reward: float = 0.75,
        hallucination_penalty: float = -1.00,
        false_abstention_penalty: float = -0.85,
        grounding_failure_penalty: float = -0.75,
        zero_quality_penalty: float = -0.30,
        min_quality_threshold: float = 0.05,
    ):
        self.cost_weight = cost_weight
        self.correct_abstention_reward = correct_abstention_reward
        self.hallucination_penalty = hallucination_penalty
        self.false_abstention_penalty = false_abstention_penalty
        self.grounding_failure_penalty = grounding_failure_penalty
        self.zero_quality_penalty = zero_quality_penalty
        self.min_quality_threshold = min_quality_threshold

    @staticmethod
    def compute_token_f1(prediction: str, reference: str) -> float:
        """Token-level F1 overlap between normalized prediction and reference answer."""
        def tokenize(s: str):
            return re.findall(r"\w+", normalize_markdown_text(s))

        pred_tokens = tokenize(prediction)
        ref_tokens = tokenize(reference)
        if not pred_tokens or not ref_tokens:
            return 0.0

        common = {}
        for token in pred_tokens:
            if token in ref_tokens:
                common[token] = min(pred_tokens.count(token), ref_tokens.count(token))
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0

        precision = num_same / len(pred_tokens)
        recall = num_same / len(ref_tokens)
        return float(2 * (precision * recall) / (precision + recall))

    @staticmethod
    def evaluate_grounding(retrieved_chunks: list, gold_evidence_snippets: list, gold_chunk_ids: list) -> float:
        """Evaluate whether retrieved chunks contain gold chunk IDs (global_id or chunk_id) and snippets."""
        if not gold_evidence_snippets and not gold_chunk_ids:
            return 0.0

        retrieved_ids = []
        for c in retrieved_chunks:
            inner = c.get("chunk", c)
            cid = inner.get("global_id", inner.get("chunk_id"))
            retrieved_ids.append(cid)

        id_hit = any(gid in retrieved_ids for gid in gold_chunk_ids) if gold_chunk_ids else False

        retrieved_text = normalize_markdown_text(" ".join([
            (c.get("text") or c.get("chunk", {}).get("text", ""))
            for c in retrieved_chunks
        ]))
        snippet_hits = sum(
            1 for s in gold_evidence_snippets
            if normalize_markdown_text(s) in retrieved_text
        )
        snippet_coverage = (snippet_hits / len(gold_evidence_snippets)) if gold_evidence_snippets else 0.0

        return float(0.5 * (1.0 if id_hit else 0.0) + 0.5 * snippet_coverage)

    @staticmethod
    def deterministic_answer_check(generated_answer: str, gold_evidence_snippets: list) -> float:
        """Check fraction of normalized gold evidence snippets present in normalized answer."""
        if not gold_evidence_snippets:
            return 0.0
        ans_norm = normalize_markdown_text(generated_answer)
        if not ans_norm:
            return 0.0
        hits = sum(1 for s in gold_evidence_snippets if normalize_markdown_text(s) in ans_norm)
        return float(hits / len(gold_evidence_snippets))

    def compute_reward(self, question_meta: dict, action_idx: int, retrieved_chunks: list, generated_answer: str) -> dict:
        """Compute V2 multi-component reward for an interaction."""
        answerable = question_meta.get("answerable", True)
        gold_snippets = question_meta.get("gold_evidence_snippets", [])
        gold_chunk_ids = question_meta.get("gold_chunk_ids", [])
        ref_answer = question_meta.get("reference_answer", "")

        is_abstain_action = (action_idx == 3)
        k_values = {0: 3, 1: 5, 2: 8, 3: 0}
        k_used = k_values.get(action_idx, 0)
        cost_penalty = self.cost_weight * (k_used / 8.0)

        # Case 1: Unanswerable Question
        if not answerable:
            if is_abstain_action:
                return {
                    "reward": float(self.correct_abstention_reward),
                    "grounding_score": 1.0,
                    "correctness_f1": 1.0,
                    "deterministic_accuracy": 1.0,
                    "answer_quality": 1.0,
                    "cost_penalty": 0.0,
                    "category": "correct_abstention",
                    "explanation": "Correctly abstained on unanswerable question."
                }
            penalty = self.hallucination_penalty - cost_penalty
            return {
                "reward": float(np.clip(penalty, -2.0, 2.0)),
                "grounding_score": 0.0,
                "correctness_f1": 0.0,
                "deterministic_accuracy": 0.0,
                "answer_quality": 0.0,
                "cost_penalty": float(cost_penalty),
                "category": "hallucination_false_positive",
                "explanation": "Failed to abstain on unanswerable query."
            }

        # Case 2: Answerable Question + Abstain
        if is_abstain_action:
            return {
                "reward": float(self.false_abstention_penalty),
                "grounding_score": 0.0,
                "correctness_f1": 0.0,
                "deterministic_accuracy": 0.0,
                "answer_quality": 0.0,
                "cost_penalty": 0.0,
                "category": "false_abstention",
                "explanation": "False abstention on answerable question."
            }

        # Case 3: Answerable Question + Retrieval
        grounding_score = self.evaluate_grounding(retrieved_chunks, gold_snippets, gold_chunk_ids)

        ans_norm = normalize_markdown_text(generated_answer)
        if not ans_norm or "does not provide enough information" in ans_norm:
            token_f1 = 0.0
            det_acc = 0.0
            answer_quality = 0.0
        else:
            token_f1 = self.compute_token_f1(generated_answer, ref_answer)
            det_acc = self.deterministic_answer_check(generated_answer, gold_snippets)
            answer_quality = 0.6 * det_acc + 0.4 * token_f1

        if grounding_score <= 0.0:
            reward = self.grounding_failure_penalty - cost_penalty
            category = "grounding_failure"
            explanation = "Grounding failure: retrieved chunks do not contain gold evidence."
        elif answer_quality < self.min_quality_threshold:
            reward = self.zero_quality_penalty - cost_penalty
            category = "zero_quality_grounded"
            explanation = f"Zero-quality answer despite grounding (G={grounding_score:.2f}, Q={answer_quality:.3f})."
        else:
            reward = (1.25 * answer_quality) + (0.35 * answer_quality * grounding_score) - cost_penalty
            category = "correct_answer"
            explanation = f"Grounded answer (G={grounding_score:.2f}, Q={answer_quality:.2f}, Cost=-{cost_penalty:.2f})."

        return {
            "reward": float(np.clip(reward, -2.0, 2.0)),
            "grounding_score": float(grounding_score),
            "correctness_f1": float(token_f1),
            "deterministic_accuracy": float(det_acc),
            "answer_quality": float(answer_quality),
            "cost_penalty": float(cost_penalty),
            "category": category,
            "explanation": explanation,
        }


class LinUCBBandit:
    """Disjoint Linear Upper Confidence Bound (LinUCB) Contextual Bandit.

    Uses per-arm Ridge regression (A_a, b_a, theta_a) with explicit UCB exploration
    parameter `alpha` and a training-only balanced warm-start schedule across all arms
    {Top-3, Top-5, Top-8, Abstain}. Evaluation uses pure greedy exploitation (explore=False).
    """

    ACTIONS = {
        0: {"name": "Top-3 Retrieval", "k": 3, "abstain": False},
        1: {"name": "Top-5 Retrieval", "k": 5, "abstain": False},
        2: {"name": "Top-8 Retrieval", "k": 8, "abstain": False},
        3: {"name": "Abstain", "k": 0, "abstain": True},
    }

    def __init__(
        self,
        feature_dim: int = 6,
        num_actions: int = 4,
        alpha: float = 0.50,
        ridge_alpha: float = 1.0,
        warm_start_rounds: int = 3,
        seed: int = 42,
    ):
        self.feature_dim = feature_dim
        self.num_actions = num_actions
        self.alpha = alpha
        self.ridge_alpha = ridge_alpha
        self.warm_start_rounds = warm_start_rounds
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.A = [self.ridge_alpha * np.eye(self.feature_dim, dtype=np.float64) for _ in range(num_actions)]
        self.b = [np.zeros(self.feature_dim, dtype=np.float64) for _ in range(num_actions)]
        self.theta = [np.zeros(self.feature_dim, dtype=np.float64) for _ in range(num_actions)]

        # Training-only balanced warm-start schedule
        self._warm_start_queue = []
        for _ in range(warm_start_rounds):
            perm = self.rng.permutation(num_actions).tolist()
            self._warm_start_queue.extend(perm)

        self.total_steps = 0
        self.arm_pull_counts = [0] * num_actions
        self.cumulative_reward = 0.0
        self.history = []

    def get_action_predictions(self, context_x: np.ndarray) -> np.ndarray:
        """Return greedy expected rewards x^T theta_a for all arms."""
        return np.array([float(np.dot(context_x, self.theta[a])) for a in range(self.num_actions)], dtype=np.float64)

    def get_ucb_scores(self, context_x: np.ndarray) -> tuple:
        """Return (ucb_scores, greedy_preds, uncertainty_bonuses) for all arms."""
        preds = self.get_action_predictions(context_x)
        bonuses = np.zeros(self.num_actions, dtype=np.float64)
        for a in range(self.num_actions):
            A_inv_x = np.linalg.solve(self.A[a], context_x)
            bonuses[a] = float(self.alpha * np.sqrt(max(0.0, float(np.dot(context_x, A_inv_x)))))
        return preds + bonuses, preds, bonuses

    def select_action(self, context_x: np.ndarray, explore: bool = True) -> tuple:
        """Select an action.

        During training (explore=True): executes balanced warm-start queue first, then UCB.
        During evaluation (explore=False): pure greedy argmax over expected rewards.
        """
        ucb_scores, greedy_preds, _ = self.get_ucb_scores(context_x)

        if explore and self._warm_start_queue:
            action_idx = int(self._warm_start_queue.pop(0))
            is_exploration = True
        elif explore:
            max_val = np.max(ucb_scores)
            best_arms = np.where(np.isclose(ucb_scores, max_val))[0]
            action_idx = int(self.rng.choice(best_arms))
            is_exploration = (action_idx != int(np.argmax(greedy_preds)))
        else:
            action_idx = int(np.argmax(greedy_preds))
            is_exploration = False

        return action_idx, is_exploration, greedy_preds

    def update(self, context_x: np.ndarray, action_idx: int, reward: float):
        """Update disjoint Ridge regression model for the chosen arm."""
        x = context_x.reshape(-1, 1)
        self.A[action_idx] += np.dot(x, x.T)
        self.b[action_idx] += (reward * context_x)
        self.theta[action_idx] = np.linalg.solve(self.A[action_idx], self.b[action_idx])

        self.total_steps += 1
        self.arm_pull_counts[action_idx] += 1
        self.cumulative_reward += reward
        self.history.append({
            "step": self.total_steps,
            "action": action_idx,
            "reward": float(reward),
            "theta_norm": float(np.linalg.norm(self.theta[action_idx])),
        })

    def get_policy_summary(self) -> dict:
        return {
            "learner": "LinUCBBandit",
            "alpha": self.alpha,
            "ridge_alpha": self.ridge_alpha,
            "warm_start_rounds": self.warm_start_rounds,
            "total_steps": self.total_steps,
            "cumulative_reward": self.cumulative_reward,
            "arm_pull_counts": {self.ACTIONS[i]["name"]: c for i, c in enumerate(self.arm_pull_counts)},
            "weights": {self.ACTIONS[i]["name"]: [round(w, 4) for w in self.theta[i].tolist()] for i in range(self.num_actions)},
        }


class BanditAdaptiveRAGV2:
    """V2 Adaptive RAG pipeline separating retrieval and generation latencies."""

    def __init__(self, semantic_retriever, baseline_retriever, generator, bandit, reward_fn=None):
        self.semantic_retriever = semantic_retriever
        self.baseline_retriever = baseline_retriever
        self.generator = generator
        self.feature_extractor = ContextFeatureExtractor(semantic_retriever, baseline_retriever)
        self.bandit = bandit
        self.reward_fn = reward_fn if reward_fn is not None else RAGRewardFunctionV2()

    def answer_question(self, query: str, update_policy: bool = False, question_meta: dict = None, explore: bool = True) -> dict:
        t_feat0 = time.perf_counter()
        context_x = self.feature_extractor.extract_features(query)
        feat_ms = (time.perf_counter() - t_feat0) * 1000.0

        if isinstance(self.bandit, LinUCBBandit):
            action_idx, is_exploring, q_values = self.bandit.select_action(context_x, explore=explore)
        else:
            action_idx, is_exploring, q_values = self.bandit.select_action(context_x)

        action_spec = self.bandit.ACTIONS[action_idx]

        if action_spec["abstain"]:
            retrieved_chunks = []
            retrieval_ms = feat_ms
            t_gen0 = time.perf_counter()
            answer_dict = {
                "answer": "The documentation does not provide enough information to answer this question.",
                "citations": [],
                "grounded": False,
            }
            generation_ms = (time.perf_counter() - t_gen0) * 1000.0
        else:
            k = action_spec["k"]
            t_ret0 = time.perf_counter()
            retrieved_chunks = self.semantic_retriever.search(query, top_k=k)
            retrieval_ms = feat_ms + (time.perf_counter() - t_ret0) * 1000.0

            t_gen0 = time.perf_counter()
            answer_dict = self.generator.generate(query, retrieved_chunks, sufficient_evidence=True)
            generation_ms = (time.perf_counter() - t_gen0) * 1000.0

        reward_info = None
        if update_policy and question_meta is not None:
            reward_info = self.reward_fn.compute_reward(
                question_meta, action_idx, retrieved_chunks, answer_dict["answer"]
            )
            self.bandit.update(context_x, action_idx, reward_info["reward"])

        return {
            "query": query,
            "action_idx": action_idx,
            "action_name": action_spec["name"],
            "k_retrieved": len(retrieved_chunks),
            "chunks_included": answer_dict.get("chunks_included", 0),
            "prompt_tokens": answer_dict.get("prompt_tokens", 0),
            "is_exploring": is_exploring,
            "context_features": context_x.tolist(),
            "predicted_q_values": q_values.tolist(),
            "answer": answer_dict["answer"],
            "citations": answer_dict["citations"],
            "retrieved_chunks": retrieved_chunks,
            "retrieval_latency_ms": retrieval_ms,
            "generation_latency_ms": generation_ms,
            "total_latency_ms": retrieval_ms + generation_ms,
            "reward_info": reward_info,
        }
