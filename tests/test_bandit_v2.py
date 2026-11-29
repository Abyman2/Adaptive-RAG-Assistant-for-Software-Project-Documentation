"""Independent Tests for V2 Reward Function (RAGRewardFunctionV2) and Reward-Hacking Prevention."""

import pytest
from src.bandit_v2 import RAGRewardFunctionV2, normalize_markdown_text


@pytest.fixture
def reward_v2():
    return RAGRewardFunctionV2()


def test_markdown_normalization_preserves_identifiers():
    assert normalize_markdown_text("Port `3000` via `npm run dev:web`") == "port 3000 via npm run dev:web"
    assert normalize_markdown_text("**Argon2id** (`ERR_SLOT_OCCUPIED`)") == "argon2id (err_slot_occupied)"


def test_zero_quality_grounded_cannot_exploit_reward(reward_v2):
    meta = {
        "question": "Which terminal command launches the CampusDesk web frontend?",
        "answerable": True,
        "gold_chunk_ids": [0],
        "gold_evidence_snippets": ["npm run dev:web", "3000"],
        "reference_answer": "Run npm run dev:web to serve the React and Vite frontend on port 3000.",
    }
    good_chunks = [{"global_id": 0, "text": "Served on port `3000` via `npm run dev:web`."}]

    for bad_ans in ["", "   ", "n", "Source: doc", "The documentation does not provide enough information."]:
        res = reward_v2.compute_reward(meta, action_idx=1, retrieved_chunks=good_chunks, generated_answer=bad_ans)
        assert res["grounding_score"] == 1.0
        assert res["reward"] < 0.0, f"Zero-quality answer '{bad_ans}' must receive negative reward, got {res['reward']}"


def test_blanket_abstention_is_strictly_negative_and_suboptimal(reward_v2):
    ans_meta = {
        "answerable": True,
        "gold_chunk_ids": [0],
        "gold_evidence_snippets": ["npm run dev:web", "3000"],
        "reference_answer": "Run npm run dev:web on port 3000.",
    }
    unans_meta = {
        "answerable": False,
        "gold_chunk_ids": [],
        "gold_evidence_snippets": [],
        "reference_answer": "The documentation does not provide enough information.",
    }
    chunks = [{"global_id": 0, "text": "Served on port `3000` via `npm run dev:web`."}]

    blanket_abstain = 0.0
    ideal = 0.0
    for _ in range(10):
        blanket_abstain += reward_v2.compute_reward(ans_meta, 3, [], "No info")["reward"]
        blanket_abstain += reward_v2.compute_reward(unans_meta, 3, [], "No info")["reward"]

        ideal += reward_v2.compute_reward(ans_meta, 0, chunks, "Run npm run dev:web on port 3000.")["reward"]
        ideal += reward_v2.compute_reward(unans_meta, 3, [], "No info")["reward"]

    assert blanket_abstain < 0.0
    assert ideal > blanket_abstain + 15.0


def test_unsupported_generation_penalized(reward_v2):
    meta = {
        "answerable": True,
        "gold_chunk_ids": [14],
        "gold_evidence_snippets": ["DATABASE_URL", "postgresql+asyncpg"],
        "reference_answer": "DATABASE_URL uses postgresql+asyncpg.",
    }
    wrong_chunks = [{"global_id": 2, "text": "APScheduler jobs expire room holds after 15 minutes."}]
    res = reward_v2.compute_reward(meta, action_idx=0, retrieved_chunks=wrong_chunks, generated_answer="postgresql+asyncpg")
    assert res["grounding_score"] == 0.0
    assert res["category"] == "grounding_failure"
    assert res["reward"] < -0.70


def test_vacuous_partial_answer_penalized_vs_complete(reward_v2):
    meta = {
        "answerable": True,
        "gold_chunk_ids": [7, 8],
        "gold_evidence_snippets": ["EdDSA (Ed25519)", "30 minutes"],
        "reference_answer": "Access tokens are signed using EdDSA (Ed25519) and valid for 30 minutes.",
    }
    chunks = [{"global_id": 7, "text": "Signed using EdDSA (Ed25519), valid for 30 minutes."}]
    res_vague = reward_v2.compute_reward(meta, 0, chunks, "tokens")
    res_complete = reward_v2.compute_reward(meta, 0, chunks, "Access tokens use EdDSA (Ed25519) for 30 minutes.")
    assert res_complete["reward"] > res_vague["reward"] + 0.80


def test_chunk_bloat_and_cost_vs_evidence_balance(reward_v2):
    meta = {
        "answerable": True,
        "gold_chunk_ids": [16],
        "gold_evidence_snippets": ["GET /metrics", "Prometheus"],
        "reference_answer": "GET /metrics exposes Prometheus counters.",
    }
    top3_hit = [{"global_id": 16, "text": "GET /metrics exposes Prometheus counters."}] * 3
    top8_hit = [{"global_id": 16, "text": "GET /metrics exposes Prometheus counters."}] * 8
    top3_miss = [{"global_id": 0, "text": "React 18 frontend."}] * 3

    r_top3_hit = reward_v2.compute_reward(meta, 0, top3_hit, "GET /metrics exposes Prometheus counters.")["reward"]
    r_top8_hit = reward_v2.compute_reward(meta, 2, top8_hit, "GET /metrics exposes Prometheus counters.")["reward"]
    r_top3_miss = reward_v2.compute_reward(meta, 0, top3_miss, "Unknown")["reward"]

    assert r_top3_hit > r_top8_hit
    assert r_top8_hit > r_top3_miss + 1.5


def test_linucb_balanced_warm_start_and_eval_greediness():
    import numpy as np
    from src.bandit_v2 import LinUCBBandit

    bandit = LinUCBBandit(feature_dim=6, num_actions=4, alpha=0.5, warm_start_rounds=2, seed=42)
    x = np.array([1.0, 0.7, 0.2, 0.5, 0.1, 0.4])

    # First 8 training steps must cover each of the 4 actions exactly 2 times
    chosen_warm = []
    for _ in range(8):
        a, is_exp, _ = bandit.select_action(x, explore=True)
        assert is_exp is True
        chosen_warm.append(a)
        bandit.update(x, a, reward=1.0 if a == 0 else -0.5)

    assert sorted(chosen_warm) == [0, 0, 1, 1, 2, 2, 3, 3]

    # Evaluation mode (explore=False) must greedily select arm 0 without forced balance
    eval_actions = [bandit.select_action(x, explore=False)[0] for _ in range(5)]
    assert eval_actions == [0, 0, 0, 0, 0]


def test_linucb_seed_reproducibility():
    import numpy as np
    from src.bandit_v2 import LinUCBBandit

    b1 = LinUCBBandit(seed=123, warm_start_rounds=2)
    b2 = LinUCBBandit(seed=123, warm_start_rounds=2)
    x = np.array([1.0, 0.5, 0.1, 0.4, 0.2, 0.3])

    seq1 = [b1.select_action(x, explore=True)[0] for _ in range(8)]
    seq2 = [b2.select_action(x, explore=True)[0] for _ in range(8)]
    assert seq1 == seq2


def test_prompt_construction_preserves_question_at_k3_k5_k8():
    from pathlib import Path
    from src.document_loader import load_directory
    from src.chunker import process_documents
    from src.generator import AnswerGenerator

    docs = sorted(load_directory(Path("sample_docs/v2")), key=lambda d: d["source"])
    chunks = process_documents(docs, chunk_size=100, overlap=25)
    gen = AnswerGenerator(max_input_tokens=1024)

    short_q = "What error code is returned with 409 Conflict when a room booking overlaps?"
    long_q = (
        "In the CampusDesk architecture, when a client submits a room reservation request "
        "to POST /api/v2/bookings with an overlapping time window, which exact HTTP status "
        "code, JSON error identifier, and PostgreSQL concurrency lock mechanism prevent double booking?"
    )

    for q in [short_q, long_q]:
        for k in [3, 5, 8]:
            retrieved = [{"chunk": c, "score": 0.5} for c in chunks[:k]]
            prompt1, cits1, inc1, tok1 = gen.build_prompt(q, retrieved)
            prompt2, cits2, inc2, tok2 = gen.build_prompt(q, retrieved)

            # Deterministic
            assert prompt1 == prompt2
            assert cits1 == cits2
            assert inc1 == inc2
            assert tok1 == tok2

            # Full question and instructions preserved; within token limit
            assert f"Question: {q}" in prompt1
            assert "Answer the software engineering question using ONLY the supplied documentation." in prompt1
            assert tok1 <= 1024
            assert 1 <= inc1 <= k

            # Citations match only included chunks
            included_sources = []
            for c in chunks[:inc1]:
                if c["source"] not in included_sources:
                    included_sources.append(c["source"])
            assert cits1 == included_sources
