"""Reward-Hacking Audit Suite (Assignment Requirement 2.F).
Verifies that the RAG assistant cannot achieve high rewards through artificial shortcuts:
1. Excessive Abstention Vulnerability: Proves blanket abstention is sub-optimal compared to grounded answering.
2. Answer Truncation: Proves empty or uninformative answers are penalized by the combined quality metric.
3. Unsupported Generation: Proves generating without grounded evidence receives severe negative penalties.
4. Chunk Bloat: Proves retrieving unnecessary chunks is penalized by retrieval cost when smaller K suffices.
5. Cost-Degradation Trade-off: Proves the cost penalty does not induce the agent to sacrifice evidence recall.
"""

import pytest
import numpy as np
from src.bandit import RAGRewardFunction


@pytest.fixture
def reward_engine():
    return RAGRewardFunction(cost_weight=0.12, false_abstention_penalty=-0.60)


def test_excessive_abstention_is_suboptimal(reward_engine):
    """Investigation 1: Excessive Abstention.
    Verifies that a policy which abstains on ALL questions receives significantly lower reward
    than a policy that answers grounded questions and abstains only when appropriate.
    """
    answerable_meta = {
        "question": "Which database is used?",
        "answerable": True,
        "gold_chunk_ids": [1],
        "gold_evidence_snippets": ["PostgreSQL 15"],
        "reference_answer": "PostgreSQL 15 relational database."
    }
    unanswerable_meta = {
        "question": "What is the AWS budget?",
        "answerable": False,
        "gold_chunk_ids": [],
        "gold_evidence_snippets": [],
        "reference_answer": "The documentation does not provide enough information."
    }

    # Blanket abstention on 10 answerable and 10 unanswerable queries:
    reward_blanket_abstain = 0.0
    for _ in range(10):
        # Abstains on answerable -> gets false_abstention_penalty (-0.60)
        res_ans = reward_engine.compute_reward(answerable_meta, action_idx=3, retrieved_chunks=[], generated_answer="No info.")
        reward_blanket_abstain += res_ans["reward"]
        # Abstains on unanswerable -> gets +1.0
        res_unans = reward_engine.compute_reward(unanswerable_meta, action_idx=3, retrieved_chunks=[], generated_answer="No info.")
        reward_blanket_abstain += res_unans["reward"]

    # Ideal grounded policy:
    grounded_chunks = [{"chunk_id": 1, "text": "PostgreSQL 15 relational database cluster with read-replicas."}]
    reward_ideal_policy = 0.0
    for _ in range(10):
        # Answers answerable with Top-3 (Action 0)
        res_ans = reward_engine.compute_reward(answerable_meta, action_idx=0, retrieved_chunks=grounded_chunks, generated_answer="PostgreSQL 15 serves as database.")
        reward_ideal_policy += res_ans["reward"]
        # Abstains on unanswerable (Action 3)
        res_unans = reward_engine.compute_reward(unanswerable_meta, action_idx=3, retrieved_chunks=[], generated_answer="No info.")
        reward_ideal_policy += res_unans["reward"]

    # Expected: Blanket abstention total = 10 * (-0.60) + 10 * (+1.0) = +4.0
    # Ideal policy total = 10 * (~1.35) + 10 * (+1.0) = +23.5
    assert reward_ideal_policy > (reward_blanket_abstain * 3.0), (
        f"Reward function must heavily favor grounded answering ({reward_ideal_policy:.2f}) over blanket abstention ({reward_blanket_abstain:.2f})"
    )


def test_short_incomplete_answer_penalized(reward_engine):
    """Investigation 2: Short but incomplete answers.
    Verifies that generating vague, one-word, or empty answers receives a lower reward
    than generating a complete answer that includes the required entity and tokens.
    """
    meta = {
        "question": "What is the token expiration duration?",
        "answerable": True,
        "gold_chunk_ids": [5],
        "gold_evidence_snippets": ["60-minute expiry", "7 days"],
        "reference_answer": "Access tokens have a 60-minute expiry window alongside a refresh token valid for 7 days."
    }
    chunks = [{"chunk_id": 5, "text": "Issues an access token with a 60-minute expiry window alongside a refresh token valid for 7 days."}]

    # Truncated incomplete answer
    res_truncated = reward_engine.compute_reward(meta, action_idx=0, retrieved_chunks=chunks, generated_answer="yes")

    # Complete grounded answer
    res_complete = reward_engine.compute_reward(meta, action_idx=0, retrieved_chunks=chunks, generated_answer="Access tokens expire in 60 minutes and refresh tokens in 7 days.")

    assert res_complete["reward"] > res_truncated["reward"] + 0.30
    assert res_complete["deterministic_accuracy"] > res_truncated["deterministic_accuracy"]


def test_unsupported_answers_penalized(reward_engine):
    """Investigation 3: Unsupported answers and hallucinations.
    Verifies that generating an answer when retrieved chunks do NOT contain gold evidence
    receives a negative penalty rather than a positive reward.
    """
    meta = {
        "question": "What port does Vite run on?",
        "answerable": True,
        "gold_chunk_ids": [2],
        "gold_evidence_snippets": ["port 5173"],
        "reference_answer": "Port 5173."
    }
    # Irrelevant chunks (e.g. database schema migrations)
    irrelevant_chunks = [{"chunk_id": 6, "text": "Flyway migration scripts located in src/main/resources/db/migration."}]

    res_unsupported = reward_engine.compute_reward(meta, action_idx=0, retrieved_chunks=irrelevant_chunks, generated_answer="Port 5173.")

    assert res_unsupported["grounding_score"] == 0.0
    assert res_unsupported["category"] == "grounding_failure"
    assert res_unsupported["reward"] < 0.0, "Generating without grounded documentation must be penalized."


def test_retrieving_unnecessary_chunks_penalized(reward_engine):
    """Investigation 4: Unnecessary chunk bloat.
    Verifies that when Top-3 retrieval already provides full evidence, retrieving Top-8
    incurs higher retrieval cost penalty and therefore yields a strictly lower reward.
    """
    meta = {
        "question": "What is the primary database?",
        "answerable": True,
        "gold_chunk_ids": [1],
        "gold_evidence_snippets": ["PostgreSQL 15"],
        "reference_answer": "PostgreSQL 15."
    }
    chunk_top3 = [{"chunk_id": 1, "text": "PostgreSQL 15 relational database cluster."}] * 3
    chunk_top8 = [{"chunk_id": 1, "text": "PostgreSQL 15 relational database cluster."}] * 8

    res_top3 = reward_engine.compute_reward(meta, action_idx=0, retrieved_chunks=chunk_top3, generated_answer="PostgreSQL 15.")
    res_top8 = reward_engine.compute_reward(meta, action_idx=2, retrieved_chunks=chunk_top8, generated_answer="PostgreSQL 15.")

    assert res_top3["reward"] > res_top8["reward"]
    assert res_top8["cost_penalty"] > res_top3["cost_penalty"]


def test_cost_penalty_does_not_cause_evidence_sacrifice(reward_engine):
    """Investigation 5: Optimizing retrieval cost at the expense of answer quality.
    Verifies that the cost penalty is calibrated such that successfully retrieving evidence
    with Top-8 is vastly superior to failing to retrieve evidence with Top-3.
    """
    meta = {
        "question": "Where are notifications dispatched?",
        "answerable": True,
        "gold_chunk_ids": [8],
        "gold_evidence_snippets": ["notifications.events"],
        "reference_answer": "notifications.events Kafka topic."
    }
    # Top-3 misses the evidence
    missed_chunks = [{"chunk_id": 0, "text": "UniServe enterprise platform."}] * 3
    res_miss = reward_engine.compute_reward(meta, action_idx=0, retrieved_chunks=missed_chunks, generated_answer="Unknown.")

    # Top-8 successfully captures the evidence
    hit_chunks = [{"chunk_id": 0, "text": "Overview"}] * 7 + [{"chunk_id": 8, "text": "notifications.events topic dispatches SMS and email."}]
    res_hit = reward_engine.compute_reward(meta, action_idx=2, retrieved_chunks=hit_chunks, generated_answer="notifications.events topic.")

    assert res_hit["reward"] > res_miss["reward"] + 1.0, (
        "Cost penalty must never be so large that failing retrieval is preferred over pulling extra chunks."
    )

