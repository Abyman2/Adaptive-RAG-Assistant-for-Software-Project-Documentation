"""Contextual Bandit Module for Adaptive RAG.
Implements:
1. ContextFeatureExtractor: Extracts normalized 6-dimensional context vectors from queries and corpus probes.
2. RAGRewardFunction: Multi-component reward combining evidence grounding, deterministic entity checks,
   reference-answer token F1, abstention appropriateness, and computational retrieval cost.
3. EpsilonGreedyBandit: Disjoint linear contextual bandit with Ridge regression updates and exploration decay.
4. BanditAdaptiveRAG: Integrated pipeline connecting contextual bandit decisions to the Project 1 RAG architecture.
"""

import math
import re
import numpy as np


class ContextFeatureExtractor:
    """Extracts informative, normalized context feature vectors x in R^6."""

    def __init__(self, semantic_retriever, baseline_retriever=None):
        self.semantic_retriever = semantic_retriever
        self.baseline_retriever = baseline_retriever
        self.feature_dim = 6
        self.feature_names = [
            "bias",
            "probe_top1_score",
            "probe_margin",
            "norm_query_length",
            "technical_entity_density",
            "lexical_overlap_score"
        ]

    def extract_features(self, query: str) -> np.ndarray:
        """Extract a 6-dimensional normalized context vector.
        
        Features:
        0. Bias term (1.0)
        1. Probe Top-1 Semantic Similarity (0.0 to 1.0)
        2. Probe Semantic Margin: top1_score - top2_score (0.0 to 1.0, ambiguity indicator)
        3. Normalized Query Length: min(1.0, len(words) / 20.0)
        4. Technical Entity Density: ratio of tokens containing code/paths/digits/acronyms
        5. Lexical Overlap Score: top-1 TF-IDF score (0.0 to 1.0)
        """
        # Feature 0: Bias
        f_bias = 1.0

        # Probe top-2 semantic results
        probe_results = self.semantic_retriever.search(query, top_k=2)
        if probe_results:
            f_top1 = float(np.clip(probe_results[0]["score"], 0.0, 1.0))
            if len(probe_results) > 1:
                f_top2 = float(np.clip(probe_results[1]["score"], 0.0, 1.0))
                f_margin = float(np.clip(f_top1 - f_top2, 0.0, 1.0))
            else:
                f_margin = f_top1
        else:
            f_top1 = 0.0
            f_margin = 0.0

        # Feature 3: Query Length
        words = query.strip().split()
        f_len = float(min(1.0, len(words) / 20.0))

        # Feature 4: Technical Entity Density
        # Detects code tokens, camelCase, snake_case, paths, numbers, or uppercase acronyms
        tech_pattern = re.compile(r"([A-Z]{2,}|[a-z]+[A-Z][a-z]*|[/\\_.:\-]|\d+)")
        tech_tokens = sum(1 for w in words if tech_pattern.search(w))
        f_tech = float(tech_tokens / max(1, len(words)))

        # Feature 5: Lexical Overlap Score
        if self.baseline_retriever is not None:
            tf_res = self.baseline_retriever.search(query, top_k=1)
            f_lex = float(np.clip(tf_res[0]["score"], 0.0, 1.0)) if tf_res else 0.0
        else:
            f_lex = 0.0

        x = np.array([f_bias, f_top1, f_margin, f_len, f_tech, f_lex], dtype=np.float64)
        return x


class RAGRewardFunction:
    """Multi-component, cheat-resistant reward function.
    
    Prevents abstention shortcuts and balances:
    - Answer correctness (deterministic entity verification + token F1)
    - Evidence grounding (presence of gold evidence snippets in retrieved context)
    - Appropriate abstention (positive reward for rejecting unanswerable queries;
      penalty for cowardice on answerable queries)
    - Retrieval / computation cost penalty (modest penalty proportional to K)
    """

    def __init__(self, cost_weight=0.12, false_abstention_penalty=-0.60):
        self.cost_weight = cost_weight
        self.false_abstention_penalty = false_abstention_penalty

    @staticmethod
    def compute_token_f1(prediction: str, reference: str) -> float:
        """Token-level F1 overlap between prediction and reference answer."""
        def tokenize(s):
            return re.findall(r"\w+", s.lower())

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
    def evaluate_grounding(retrieved_chunks, gold_evidence_snippets, gold_chunk_ids) -> float:
        """Evaluates whether retrieved chunks contain gold evidence and correct sections."""
        if not gold_evidence_snippets and not gold_chunk_ids:
            return 0.0

        retrieved_ids = [c.get("chunk_id", c.get("chunk", {}).get("chunk_id")) for c in retrieved_chunks]
        id_hit = any(gid in retrieved_ids for gid in gold_chunk_ids) if gold_chunk_ids else False

        retrieved_text = " ".join([
            (c.get("text") or c.get("chunk", {}).get("text", "")).lower()
            for c in retrieved_chunks
        ])
        snippet_hits = sum(1 for s in gold_evidence_snippets if s.lower() in retrieved_text)
        snippet_coverage = (snippet_hits / len(gold_evidence_snippets)) if gold_evidence_snippets else 0.0

        # Weighted grounding score
        grounding_score = 0.5 * (1.0 if id_hit else 0.0) + 0.5 * snippet_coverage
        return float(grounding_score)

    @staticmethod
    def deterministic_answer_check(generated_answer: str, gold_evidence_snippets: list) -> float:
        """Checks if the generated answer contains the key factual entity snippets."""
        if not gold_evidence_snippets:
            return 0.0
        ans_lower = generated_answer.lower()
        hits = sum(1 for s in gold_evidence_snippets if s.lower() in ans_lower)
        return float(hits / len(gold_evidence_snippets))

    def compute_reward(self, question_meta: dict, action_idx: int, retrieved_chunks: list, generated_answer: str) -> dict:
        """Calculate multi-component reward.
        
        Action Space:
            0: Top-3 retrieval + generate
            1: Top-5 retrieval + generate
            2: Top-8 retrieval + generate
            3: Abstain (K=0)
            
        Returns dict containing:
            - reward: float
            - grounding_score: float
            - correctness_f1: float
            - deterministic_accuracy: float
            - cost_penalty: float
            - category: 'correct_answer' | 'grounding_failure' | 'correct_abstention' | 
                        'false_abstention' | 'hallucination_false_positive'
        """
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
                # Correct Abstention (True Negative)
                return {
                    "reward": 1.0,
                    "grounding_score": 1.0,
                    "correctness_f1": 1.0,
                    "deterministic_accuracy": 1.0,
                    "cost_penalty": 0.0,
                    "category": "correct_abstention",
                    "explanation": "Correctly abstained on unanswerable question."
                }
            else:
                # False Positive: Retrieved & Generated on out-of-scope query (Hallucination hazard)
                penalty = -1.0 - cost_penalty
                return {
                    "reward": penalty,
                    "grounding_score": 0.0,
                    "correctness_f1": 0.0,
                    "deterministic_accuracy": 0.0,
                    "cost_penalty": cost_penalty,
                    "category": "hallucination_false_positive",
                    "explanation": "Failed to abstain: generated ungrounded answer for out-of-domain query."
                }

        # Case 2: Answerable Question
        if is_abstain_action:
            # False Negative: Cowardly refusal when documentation exists
            return {
                "reward": self.false_abstention_penalty,
                "grounding_score": 0.0,
                "correctness_f1": 0.0,
                "deterministic_accuracy": 0.0,
                "cost_penalty": 0.0,
                "category": "false_abstention",
                "explanation": "False abstention: refused to answer despite documentation being present."
            }

        # Case 3: Answerable Question & Retrieved Chunks
        grounding_score = self.evaluate_grounding(retrieved_chunks, gold_snippets, gold_chunk_ids)
        token_f1 = self.compute_token_f1(generated_answer, ref_answer)
        det_acc = self.deterministic_answer_check(generated_answer, gold_snippets)

        # Combined answer quality (50% deterministic key entity presence, 50% token F1)
        answer_quality = 0.5 * det_acc + 0.5 * token_f1

        if grounding_score > 0.0:
            # Successfully grounded retrieval
            reward = (1.0 * answer_quality) + (0.5 * grounding_score) - cost_penalty
            category = "correct_answer"
            explanation = f"Grounded answer (G={grounding_score:.2f}, Q={answer_quality:.2f}, Cost=-{cost_penalty:.2f})."
        else:
            # Retrieval failure: generated in the dark without facts
            reward = -0.60 - cost_penalty
            category = "grounding_failure"
            explanation = "Grounding failure: retrieved chunks do not contain gold evidence."

        return {
            "reward": float(np.clip(reward, -2.0, 2.0)),
            "grounding_score": float(grounding_score),
            "correctness_f1": float(token_f1),
            "deterministic_accuracy": float(det_acc),
            "cost_penalty": float(cost_penalty),
            "category": category,
            "explanation": explanation
        }


class EpsilonGreedyBandit:
    """Disjoint Linear Contextual Bandit with Ridge Regression and epsilon-greedy exploration.
    
    For each arm a in {0, 1, 2, 3}:
        Maintains precision matrix A_a (d x d) and response vector b_a (d).
        Predicts reward: r_hat(x, a) = x^T * (A_a^-1 * b_a)
    """

    ACTIONS = {
        0: {"name": "Top-3 Retrieval", "k": 3, "abstain": False},
        1: {"name": "Top-5 Retrieval", "k": 5, "abstain": False},
        2: {"name": "Top-8 Retrieval", "k": 8, "abstain": False},
        3: {"name": "Abstain", "k": 0, "abstain": True}
    }

    def __init__(self, feature_dim=6, num_actions=4, epsilon=0.20, epsilon_decay=0.985, min_epsilon=0.05, ridge_alpha=1.0, seed=42):
        self.feature_dim = feature_dim
        self.num_actions = num_actions
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.ridge_alpha = ridge_alpha
        self.rng = np.random.RandomState(seed)

        # Per-arm Ridge regression matrices
        self.A = [self.ridge_alpha * np.eye(self.feature_dim, dtype=np.float64) for _ in range(num_actions)]
        self.b = [np.zeros(self.feature_dim, dtype=np.float64) for _ in range(num_actions)]
        self.theta = [np.zeros(self.feature_dim, dtype=np.float64) for _ in range(num_actions)]

        # Audit telemetry
        self.total_steps = 0
        self.arm_pull_counts = [0] * num_actions
        self.cumulative_reward = 0.0
        self.history = []

    def get_action_predictions(self, context_x: np.ndarray) -> np.ndarray:
        """Compute expected reward for all actions given context x."""
        preds = np.zeros(self.num_actions, dtype=np.float64)
        for a in range(self.num_actions):
            preds[a] = float(np.dot(context_x, self.theta[a]))
        return preds

    def select_action(self, context_x: np.ndarray) -> tuple:
        """Select action via epsilon-greedy policy.
        
        Returns:
            action_idx (int): Chosen action [0..3]
            is_exploration (bool): True if chosen randomly
            predicted_rewards (np.ndarray): Predicted rewards for all arms
        """
        predicted_rewards = self.get_action_predictions(context_x)

        if self.rng.rand() < self.epsilon:
            action_idx = int(self.rng.randint(0, self.num_actions))
            is_exploration = True
        else:
            action_idx = int(np.argmax(predicted_rewards))
            is_exploration = False

        return action_idx, is_exploration, predicted_rewards

    def update(self, context_x: np.ndarray, action_idx: int, reward: float):
        """Update the Ridge regression model for the chosen action."""
        x = context_x.reshape(-1, 1)
        self.A[action_idx] += np.dot(x, x.T)
        self.b[action_idx] += (reward * context_x)
        # Solve A_a * theta_a = b_a
        self.theta[action_idx] = np.linalg.solve(self.A[action_idx], self.b[action_idx])

        self.total_steps += 1
        self.arm_pull_counts[action_idx] += 1
        self.cumulative_reward += reward

        # Decay exploration rate
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        self.history.append({
            "step": self.total_steps,
            "action": action_idx,
            "reward": reward,
            "epsilon": self.epsilon,
            "theta_norm": float(np.linalg.norm(self.theta[action_idx]))
        })

    def get_policy_summary(self) -> dict:
        """Return audit telemetry regarding arm weights, pull frequencies, and exploration state."""
        return {
            "total_steps": self.total_steps,
            "current_epsilon": self.epsilon,
            "cumulative_reward": self.cumulative_reward,
            "arm_pull_counts": {self.ACTIONS[i]["name"]: count for i, count in enumerate(self.arm_pull_counts)},
            "weights": {self.ACTIONS[i]["name"]: [round(w, 4) for w in self.theta[i].tolist()] for i in range(self.num_actions)}
        }


class BanditAdaptiveRAG:
    """Integrated pipeline combining Feature Extraction, Contextual Bandit, and RAG components."""

    def __init__(self, semantic_retriever, baseline_retriever, generator, bandit=None):
        self.semantic_retriever = semantic_retriever
        self.baseline_retriever = baseline_retriever
        self.generator = generator
        self.feature_extractor = ContextFeatureExtractor(semantic_retriever, baseline_retriever)
        self.bandit = bandit if bandit is not None else EpsilonGreedyBandit()
        self.reward_fn = RAGRewardFunction()

    def answer_question(self, query: str, update_policy=False, question_meta=None) -> dict:
        """Execute end-to-end question answering driven by the Contextual Bandit.
        
        Args:
            query: Developer question string.
            update_policy: If True, uses question_meta to compute reward and update bandit.
            question_meta: Ground truth metadata dict for training feedback.
            
        Returns:
            dict with decision, answer, context, citations, and bandit telemetry.
        """
        # 1. Feature Extraction
        context_x = self.feature_extractor.extract_features(query)

        # 2. Action Selection
        action_idx, is_exploring, q_values = self.bandit.select_action(context_x)
        action_spec = self.bandit.ACTIONS[action_idx]

        # 3. Execution of Action
        if action_spec["abstain"]:
            retrieved_chunks = []
            answer_dict = {
                "answer": "The documentation does not provide enough information to answer this question.",
                "citations": [],
                "grounded": False
            }
        else:
            k = action_spec["k"]
            retrieved_chunks = self.semantic_retriever.search(query, top_k=k)
            answer_dict = self.generator.generate(query, retrieved_chunks, sufficient_evidence=True)

        # 4. Optional Policy Feedback Update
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
            "is_exploring": is_exploring,
            "context_features": context_x.tolist(),
            "predicted_q_values": q_values.tolist(),
            "answer": answer_dict["answer"],
            "citations": answer_dict["citations"],
            "retrieved_chunks": retrieved_chunks,
            "reward_info": reward_info
        }

