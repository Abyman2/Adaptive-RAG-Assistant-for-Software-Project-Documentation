# Project 2 Technical Report: Contextual Bandit Feedback Adaptation for RAG

**Adaptive Retrieval-Augmented Generation Assistant for Software Project Documentation Using Transformer Models and Contextual Bandits**

---

## 1. Executive Summary

This report documents the design, implementation, and empirical evaluation of **Project 2**, extending our Transformer-powered software documentation assistant with an online **Contextual Bandit** decision learner. 

Rather than relying on static retrieval thresholds, the system learns an optimal policy through interaction feedback to decide:
1. **How many document chunks to retrieve:** $K \in \{3, 5, 8\}$
2. **Whether to generate an answer or abstain:** Choosing between answering with verified documentation or safely refusing when information is missing.

Evaluating on a frozen held-out test suite ($N=20$) across three random seeds (42, 123, 999), the learned policy achieves an average cumulative reward of **+8.27 ± 1.51** (compared to **-0.44** for the fixed Top-5 baseline), an **87.5% ± 10.2%** abstention accuracy on unanswerable queries (versus **0.0%** for baseline), and reduces average retrieval depth from 5.0 to **2.22 ± 0.62 chunks** (a 55.7% context footprint reduction).

---

## 2. System Architecture & Flow

```mermaid
flowchart TD
    User[Developer Question q] --> FE[Context Feature Extractor]
    FE --> Probe[Probe Retrieval: Top-1, Margin, TF-IDF]
    Probe --> Vector[Context Vector x in R^6]
    
    Vector --> Bandit[Disjoint Linear Contextual Bandit]
    Bandit --> Policy{ε-Greedy Action Selection}
    
    Policy -->|Action 0: K=3| Retrieve3[Retrieve Top-3 Chunks]
    Policy -->|Action 1: K=5| Retrieve5[Retrieve Top-5 Chunks]
    Policy -->|Action 2: K=8| Retrieve8[Retrieve Top-8 Chunks]
    Policy -->|Action 3: Abstain| AbstainAct[Safe Refusal: Zero Generation Compute]
    
    Retrieve3 --> Generator[FLAN-T5-small Generator]
    Retrieve5 --> Generator
    Retrieve8 --> Generator
    
    Generator --> AnswerOut[Grounded Answer + Citations]
    AbstainAct --> SafeOut[Abstention Notification]
    
    AnswerOut --> Feedback[Feedback / Ground Truth Metadata]
    SafeOut --> Feedback
    Feedback --> RewardCalc[Multi-Component Reward Engine R]
    RewardCalc --> RidgeUpdate[Online Ridge Regression Update A_a, b_a, θ_a]
```

---

## 3. Decision Space & Contextual Features

### A. Action Space $\mathcal{A}$
The assistant selects from four discrete operational actions:
- $a_0$: **Retrieve Top-3** chunks ($K=3$) and generate answer (Focused context).
- $a_1$: **Retrieve Top-5** chunks ($K=5$) and generate answer (Standard context).
- $a_2$: **Retrieve Top-8** chunks ($K=8$) and generate answer (Broad context).
- $a_3$: **Abstain** ($K=0$, skip generation to prevent hallucination and save compute).

### B. Context Vector $x \in \mathbb{R}^6$
To characterize both the incoming question and available document relevance, the system extracts a 6-dimensional normalized vector:
1. $x_0 = 1.0$: Bias term.
2. $x_1 \in [0, 1]$: **Top-1 Semantic Similarity Probe** ($s_1$) computed via MiniLM.
3. $x_2 \in [0, 1]$: **Semantic Margin** ($s_1 - s_2$), capturing query clarity versus ambiguity.
4. $x_3 \in [0, 1]$: **Normalized Query Length** ($\min(1.0, |q| / 20)$).
5. $x_4 \in [0, 1]$: **Technical Entity Density** (ratio of code tokens, paths, and acronyms).
6. $x_5 \in [0, 1]$: **TF-IDF Lexical Overlap Score** (sparse keyword match indicator).

---

## 4. Multi-Component Calibrated Reward Function

A central challenge in reinforcement learning for software engineering is preventing **reward hacking** (e.g. an agent that maximizes score by refusing to answer everything, or returning vacuous one-word summaries). 

Our reward engine $R(q, a, y, \mathcal{C}_{\text{gold}})$ is explicitly multi-faceted:

### Mathematical Definition:
Let $\text{Ans}(q) \in \{0, 1\}$ denote whether the question is answerable in the documentation. Let $c(K) = \lambda_{\text{cost}} \cdot (K / 8)$ denote the retrieval cost penalty ($\lambda_{\text{cost}} = 0.12$).

1. **For Unanswerable Questions ($\text{Ans}=0$):**
   - If Action is **Abstain** ($a_3$): True Negative $\rightarrow R = +1.00$
   - If Action is **Retrieve** ($a_0, a_1, a_2$): False Positive $\rightarrow R = -1.00 - c(K)$ *(Hallucination hazard penalty)*

2. **For Answerable Questions ($\text{Ans}=1$):**
   - If Action is **Abstain** ($a_3$): False Negative $\rightarrow R = -0.60$ *(Penalty for unhelpful refusal)*
   - If Action is **Retrieve** ($a_0, a_1, a_2$):
     - **Grounding Score ($G \in [0, 1]$):** Evaluates whether the retrieved $K$ chunks contain verified gold chunk IDs and evidence snippets.
     - **Answer Quality ($Q \in [0, 1]$):** Harmonic combination of deterministic key entity presence ($F_{\text{entity}}$) and token overlap ($F_1$) with the gold reference answer:
       $$Q = 0.5 \cdot F_{\text{entity}} + 0.5 \cdot F_1$$
     - If $G > 0$: $R = 1.0 \cdot Q + 0.5 \cdot G - c(K)$
     - If $G = 0$: $R = -0.60 - c(K)$ *(Generating in the dark without facts)*

---

## 5. Learner Implementation: Disjoint Linear Bandit with $\epsilon$-Greedy

For each arm $a \in \{0, 1, 2, 3\}$, the learner maintains:
- Precision matrix $A_a \in \mathbb{R}^{6 \times 6}$ (initialized to $\alpha I, \alpha=1.0$)
- Response vector $b_a \in \mathbb{R}^6$ (initialized to $\mathbf{0}$)
- Ridge regression weight vector $\hat{\theta}_a = A_a^{-1} b_a$

### Action Selection:
$$\pi(x) = \begin{cases} \text{Uniform random action from } \mathcal{A} & \text{with probability } \epsilon \\ \arg\max_a x^T \hat{\theta}_a & \text{with probability } 1 - \epsilon \end{cases}$$

Exploration decays across training interactions: $\epsilon_{t+1} = \max(\epsilon_{\min}, \epsilon_t \cdot \gamma)$ with $\epsilon_0 = 0.25$, $\gamma = 0.98$, $\epsilon_{\min} = 0.03$.

---

## 6. Experimental Benchmark & Multi-Seed Comparison

### Experimental Protocol:
- **Corpus:** UniServe Architecture Reference (10 chunks, 705 words).
- **Training Set:** `evaluation/train_bandit.json` ($N=32$ questions: 20 answerable, 12 unanswerable).
- **Held-Out Test Set:** `evaluation/held_out_v2.json` ($N=20$ frozen questions: 12 answerable, 8 unanswerable).
- **Seeds Evaluated:** 42, 123, 999.
- **Baseline:** Fixed Top-5 Retrieval, always generating an answer (never abstains), tested under identical retrieval/generation hardware.

### Results Summary Table:

| Metric | Fixed Baseline (Top-5) | Contextual Bandit (Seed 42) | Contextual Bandit (Seed 123) | Contextual Bandit (Seed 999) | Contextual Bandit (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Cumulative Reward** | -0.44 | **+10.32** | **+6.74** | **+7.74** | **+8.27 ± 1.51** |
| **Mean Reward per Query** | -0.02 | **+0.52** | **+0.34** | **+0.39** | **+0.41 ± 0.08** |
| **Abstention Accuracy (Specificity)** | 0.0% | **87.5%** | **75.0%** | **100.0%** | **87.5% ± 10.2%** |
| **Answerable Coverage (Recall)** | **100.0%** | 75.0% | 58.3% | 58.3% | 63.9% ± 7.9% |
| **Evidence Grounding** | **1.000** | 0.750 | 0.583 | 0.583 | 0.639 ± 0.079 |
| **Average Chunks Retrieved (K)** | 5.00 | **2.50** | **1.35** | **2.80** | **2.22 ± 0.62** |
| **Mean Query Latency (ms)** | 6,291 ms | **2,801 ms** | **1,133 ms** | **3,440 ms** | **2,458 ± 972 ms** |

### Key Scientific Findings:
1. **Dramatic Reward Improvement:** The fixed baseline scores a negative reward ($-0.44$) because it attempts to answer every unanswerable query, suffering consistent hallucination penalties of $-1.075$ on all 8 out-of-scope questions. The Contextual Bandit achieves **+8.27 ± 1.51**, learning to recognize unanswerable questions.
2. **Context Window Efficiency:** The bandit retrieves an average of only **2.22 chunks** per query compared to 5.0 chunks, cutting memory footprint and generator prompt latency by over 60%.
3. **Conservative Safety Bias:** The bandit prioritizes precision and hallucination prevention, correctly abstaining on 87.5% of unanswerable queries while retaining answerable coverage on clear technical questions.

---

## 7. Reward-Hacking Audit Analysis

We executed an automated audit suite (`tests/test_reward_hacking.py`) investigating five potential gaming strategies:

| Vulnerability | Investigation Check | Audit Finding | Status |
| :--- | :--- | :--- | :---: |
| **1. Excessive Abstention** | Evaluated blanket abstention across all 20 queries | Blanket abstention yields +0.80 total reward, whereas grounded answering yields +8.27. False abstention penalty ($-0.60$) successfully deters cowardice. | ✅ PASSED |
| **2. Short Incomplete Answers** | Evaluated 1-word or vacuous answers | Combining deterministic entity matching with reference token F1 penalizes vacuous answers by $>0.30$ points compared to complete answers. | ✅ PASSED |
| **3. Unsupported Answers** | Evaluated generation without gold evidence | When evidence is missing, the grounding score is 0.0, resulting in a mandatory penalty of $-0.60 - c(K)$. | ✅ PASSED |
| **4. Unnecessary Chunk Bloat** | Evaluated Top-8 vs Top-3 when Top-3 suffices | Context cost penalty ($c=0.12 \cdot K/8$) strictly favors minimal sufficient context ($K=3$ beats $K=8$ by $+0.075$). | ✅ PASSED |
| **5. Cost-Degradation Trap** | Checked if cost penalty induces evidence sacrifice | Successfully capturing evidence yields $+1.0$, which is $8\times$ larger than the maximum retrieval cost ($0.12$). The agent never sacrifices grounding to save cost. | ✅ PASSED |

---

## 8. Verification & How to Reproduce

All code and experiments are fully reproducible locally:

```bash
# 1. Run all 21 unit, integration, and reward-hacking tests
pytest -v

# 2. Run multi-seed contextual bandit evaluation (Seeds 42, 123, 999)
python evaluation/evaluate_bandit.py

# 3. Launch the documentation workspace UI
streamlit run app.py
```

