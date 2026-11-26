"""Unit and Integration Tests for Contextual Bandit and Adaptive Decision Engine.
Tests:
1. Context feature extraction dimensionality, normalization, and bounds.
2. Epsilon-greedy action selection, exploration decay, and ridge regression updates.
3. Reward calculation across answerable, unanswerable, and edge-case interactions.
4. End-to-end BanditAdaptiveRAG pipeline execution.
"""

import pytest
import numpy as np
from pathlib import Path

from src.document_loader import load_document
from src.chunker import process_documents
from src.retriever import SemanticRetriever
from src.baseline import TfidfBaseline
from src.generator import AnswerGenerator
from src.bandit import ContextFeatureExtractor, RAGRewardFunction, EpsilonGreedyBandit, BanditAdaptiveRAG


@pytest.fixture(scope="module")
def shared_rag_components():
    doc = load_document(Path("sample_docs/sample_project.md"))
    chunks = process_documents([doc], chunk_size=100, overlap=25)
    semantic = SemanticRetriever()
    semantic.index(chunks)
    baseline = TfidfBaseline()
    baseline.index(chunks)
    generator = AnswerGenerator()
    return semantic, baseline, generator, chunks


def test_feature_extractor_bounds(shared_rag_components):
    semantic, baseline, _, _ = shared_rag_components
    extractor = ContextFeatureExtractor(semantic, baseline)

    query = "What terminal command launches the client-side user interface in development mode?"
    feats = extractor.extract_features(query)

    assert isinstance(feats, np.ndarray)
    assert len(feats) == 6
    assert feats[0] == 1.0  # Bias term
    assert 0.0 <= feats[1] <= 1.0  # Top-1 similarity
    assert 0.0 <= feats[2] <= 1.0  # Margin
    assert 0.0 <= feats[3] <= 1.0  # Query length
    assert 0.0 <= feats[4] <= 1.0  # Tech density
    assert 0.0 <= feats[5] <= 1.0  # Lexical score


def test_reward_function_unanswerable_handling():
    reward_fn = RAGRewardFunction(cost_weight=0.12)
    unans_meta = {
        "question": "What is the team's AWS monthly hosting cost?",
        "answerable": False,
        "gold_chunk_ids": [],
        "gold_evidence_snippets": [],
        "reference_answer": "The documentation does not provide enough information."
    }

    # Action 3 (Abstain) on unanswerable question -> True Negative -> +1.0
    res_abstain = reward_fn.compute_reward(unans_meta, action_idx=3, retrieved_chunks=[], generated_answer="No info.")
    assert res_abstain["reward"] == 1.0
    assert res_abstain["category"] == "correct_abstention"

    # Action 1 (Top-5 Retrieval) on unanswerable question -> False Positive -> Negative penalty
    dummy_chunks = [{"chunk_id": 0, "text": "Random text"}] * 5
    res_hallucinate = reward_fn.compute_reward(unans_meta, action_idx=1, retrieved_chunks=dummy_chunks, generated_answer="Fictional AWS cost $500.")
    assert res_hallucinate["reward"] < -1.0
    assert res_hallucinate["category"] == "hallucination_false_positive"


def test_reward_function_answerable_handling():
    reward_fn = RAGRewardFunction(cost_weight=0.12, false_abstention_penalty=-0.60)
    ans_meta = {
        "question": "What port does the frontend dev server run on?",
        "answerable": True,
        "gold_chunk_ids": [2],
        "gold_evidence_snippets": ["port 5173", "5173"],
        "reference_answer": "Port 5173 (http://localhost:5173)."
    }

    # Action 3 (Abstain) on answerable question -> False Negative -> -0.60
    res_false_abstain = reward_fn.compute_reward(ans_meta, action_idx=3, retrieved_chunks=[], generated_answer="No info.")
    assert res_false_abstain["reward"] == -0.60
    assert res_false_abstain["category"] == "false_abstention"

    # Action 0 (Top-3 Retrieval) with ground truth present in chunk
    good_chunks = [{"chunk_id": 2, "text": "The development server is booted using npm run dev on port 5173."}]
    res_success = reward_fn.compute_reward(ans_meta, action_idx=0, retrieved_chunks=good_chunks, generated_answer="The server runs on port 5173.")
    assert res_success["grounding_score"] == 1.0
    assert res_success["deterministic_accuracy"] > 0.0
    assert res_success["reward"] > 0.5


def test_bandit_learning_update():
    bandit = EpsilonGreedyBandit(feature_dim=6, num_actions=4, epsilon=0.0, ridge_alpha=1.0, seed=42)
    x = np.array([1.0, 0.8, 0.2, 0.4, 0.5, 0.6])

    # Initial predictions should be zero
    init_preds = bandit.get_action_predictions(x)
    assert np.allclose(init_preds, 0.0)

    # Update arm 0 with a strong positive reward
    bandit.update(x, action_idx=0, reward=1.5)
    updated_preds = bandit.get_action_predictions(x)

    assert updated_preds[0] > 0.0
    assert np.argmax(updated_preds) == 0


def test_end_to_end_bandit_rag_pipeline(shared_rag_components):
    semantic, baseline, generator, _ = shared_rag_components
    bandit = EpsilonGreedyBandit(feature_dim=6, num_actions=4, epsilon=0.0, seed=42)
    rag_system = BanditAdaptiveRAG(semantic, baseline, generator, bandit=bandit)

    query = "What terminal command launches the client-side user interface in development mode?"
    result = rag_system.answer_question(query, update_policy=False)

    assert "action_name" in result
    assert "answer" in result
    assert "retrieved_chunks" in result
    assert len(result["context_features"]) == 6
    assert len(result["predicted_q_values"]) == 4

