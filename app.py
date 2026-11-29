"""Adaptive RAG Assistant for Software Project Documentation.
A professional developer documentation workspace featuring:
01. Overview - Landing hub with system status, telemetry, and quick actions.
02. Project Workspace - Document ingestion, repository explorer, and chunk inspector.
03. AI Documentation Assistant - Grounded technical Q&A with Heuristic & Contextual Bandit modes.
04. Retrieval Lab - Side-by-side diagnostic: TF-IDF vs MiniLM vs Adaptive Policy.
05. Evaluation Center - Held-out benchmarks, failure analysis, and Project 2 Multi-Seed Bandit comparison.
06. Adaptive Policy - Interactive threshold controls and Contextual Bandit learned policy weights.
"""

import os
import tempfile
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st

# Configure offline mode for local Hugging Face model cache
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.document_loader import load_document, load_directory, SUPPORTED_EXTENSIONS
from src.chunker import process_documents
from src.ingestion import (
    DEFAULT_CLEANING_PROFILE,
    DEFAULT_KB_DIR,
    ingest_directory,
    ingest_documents,
    ingest_single_file,
)
from src.kb_cleaner import VALID_CLEANING_PROFILES
from src.retriever import SemanticRetriever
from src.adaptive_retrieval import AdaptiveRetriever
from src.generator import AnswerGenerator
from src.baseline import TfidfBaseline
from src.bandit import EpsilonGreedyBandit, BanditAdaptiveRAG, RAGRewardFunction


st.set_page_config(
    page_title="Adaptive RAG | Developer Documentation Workspace",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Deep Navy / Charcoal Modern Developer IDE Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Top Header Breadcrumb Bar */
    .top-nav-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 16px;
        background: #0e1424;
        border: 1px solid #1e293b;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    
    .breadcrumb-text {
        font-size: 0.88rem;
        color: #94a3b8;
        font-family: 'JetBrains Mono', monospace;
    }
    .breadcrumb-text span {
        color: #60a5fa;
        font-weight: 600;
    }
    
    /* Workspace Cards */
    .workspace-card {
        background: linear-gradient(145deg, #0e1424, #0a0f1d);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }
    
    .kpi-tile {
        background: #0e1424;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 14px 18px;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.76rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.45rem;
        color: #f1f5f9;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 2px;
    }
    
    /* Grounded Answer Card */
    .answer-card {
        background: linear-gradient(145deg, #0c1830, #081020);
        border: 1px solid #2563eb;
        border-left: 5px solid #3b82f6;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 16px;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.12);
    }
    
    .abstain-card {
        background: linear-gradient(145deg, #241113, #18090a);
        border: 1px solid #dc2626;
        border-left: 5px solid #ef4444;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 16px;
        box-shadow: 0 8px 24px rgba(239, 68, 68, 0.15);
    }

    /* Status Badges */
    .badge-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.3px;
        font-family: 'JetBrains Mono', monospace;
    }
    .badge-focused {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid #059669;
    }
    .badge-expanded {
        background: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border: 1px solid #2563eb;
    }
    .badge-broad {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid #d97706;
    }
    .badge-abstain {
        background: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid #dc2626;
    }
    
    /* Evidence Inspector Sidebar Card */
    .inspector-panel {
        background: #080d19;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 18px;
    }
    
    /* Code quote */
    .evidence-quote {
        background: #060a14;
        border-left: 3px solid #8b5cf6;
        padding: 10px 14px;
        border-radius: 0 6px 6px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.84rem;
        color: #cbd5e1;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing Neural Pipeline (MiniLM-L6-v2 & FLAN-T5-small)...")
def load_models():
    """Load and cache the dense retriever, adaptive controller, generator, and baseline."""
    semantic = SemanticRetriever()
    adaptive = AdaptiveRetriever(semantic, min_threshold=0.42)
    generator = AnswerGenerator()
    baseline = TfidfBaseline()
    
    # Contextual Bandit initialized with seed 42
    bandit = EpsilonGreedyBandit(feature_dim=6, num_actions=4, epsilon=0.05, seed=42)
    bandit_rag = BanditAdaptiveRAG(semantic, baseline, generator, bandit=bandit)
    
    return semantic, adaptive, generator, baseline, bandit_rag


def clean_generated_answer(raw_answer: str) -> str:
    """Format and clean generated answers, removing raw prompt artifacts."""
    ans = raw_answer.strip()
    if ans.lower().startswith("answer:"):
        ans = ans[7:].strip()
    if ans and not ans.endswith((".", "!", "?")):
        ans += "."
    return ans


def ensure_workspace_initialized(semantic, baseline, profile: str = DEFAULT_CLEANING_PROFILE):
    """Auto-load the validated Knowledge Base (boilerplate_only by default) on startup."""
    if "cleaning_profile" not in st.session_state:
        st.session_state.cleaning_profile = profile
    if "documents" not in st.session_state or not st.session_state.get("indexed", False):
        active_profile = st.session_state.cleaning_profile
        if DEFAULT_KB_DIR.is_dir():
            docs, chunks, _ = ingest_directory(DEFAULT_KB_DIR, profile=active_profile)
            st.session_state.documents = docs
            st.session_state.active_project_name = f"SE Knowledge Base ({active_profile})"
            st.session_state.chunks = chunks
            semantic.index(chunks)
            baseline.index(chunks)
            st.session_state.indexed = True
            st.session_state.query_history = []
        else:
            sample_path = Path("sample_docs/sample_project.md")
            if sample_path.exists():
                docs, chunks, _ = ingest_single_file(sample_path, profile=active_profile)
                st.session_state.documents = docs
                st.session_state.active_project_name = f"UniServe Architecture ({active_profile})"
                st.session_state.chunks = chunks
                semantic.index(chunks)
                baseline.index(chunks)
                st.session_state.indexed = True
                st.session_state.query_history = []


def main():
    # Load Models
    semantic, adaptive, generator, baseline, bandit_rag = load_models()
    ensure_workspace_initialized(semantic, baseline)

    # Session State defaults for thresholds
    if "focused_thresh" not in st.session_state:
        st.session_state.focused_thresh = 0.55
    if "expanded_thresh" not in st.session_state:
        st.session_state.expanded_thresh = 0.35
    if "min_thresh" not in st.session_state:
        st.session_state.min_thresh = 0.42

    # Sync adaptive retriever with current session thresholds
    adaptive.focused_threshold = st.session_state.focused_thresh
    adaptive.expanded_threshold = st.session_state.expanded_thresh
    adaptive.min_threshold = st.session_state.min_thresh

    # -------------------------------------------------------------
    # Persistent Left Sidebar (Workspace Navigation & Status)
    # -------------------------------------------------------------
    with st.sidebar:
        st.markdown("""
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:18px;">
            <div style="background: linear-gradient(135deg, #2563eb, #8b5cf6); padding:8px 10px; border-radius:8px; font-size:1.1rem; color:white; font-weight:bold;">
                ⚡
            </div>
            <div>
                <div style="font-weight:700; color:#f1f5f9; font-size:1.05rem; letter-spacing:0.3px;">Adaptive RAG</div>
                <div style="font-size:0.75rem; color:#60a5fa; font-family:'JetBrains Mono', monospace;">Bandit & Transformer Workspace</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Active Project Selector badge
        proj_name = st.session_state.get("active_project_name", "UniServe Architecture")
        st.markdown(f"""
        <div style="background:#0e1526; border:1px solid #1e293b; border-radius:8px; padding:8px 12px; margin-bottom:20px;">
            <span style="font-size:0.7rem; color:#94a3b8; text-transform:uppercase; font-weight:600;">Active Workspace</span>
            <div style="color:#34d399; font-weight:600; font-size:0.88rem; display:flex; align-items:center; gap:6px; margin-top:2px;">
                <span style="height:8px; width:8px; background:#10b981; border-radius:50%; display:inline-block;"></span>
                {proj_name}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.caption("WORKSPACE")
        nav_choice = st.radio(
            "Navigate Workspace:",
            [
                "01. Overview",
                "02. Project Workspace",
                "03. AI Assistant",
                "04. Retrieval Lab",
                "05. Evaluation Center",
                "06. Adaptive Policy"
            ],
            label_visibility="collapsed"
        )

        st.markdown("---")
        st.caption("SYSTEM TELEMETRY")
        st.markdown("""
        <div style="font-size:0.78rem; color:#94a3b8; line-height:1.7;">
            • <strong>Runtime:</strong> <span style="color:#34d399;">CPU Local Inference</span><br/>
            • <strong>Retriever:</strong> <code>all-MiniLM-L6-v2</code><br/>
            • <strong>Generator:</strong> <code>flan-t5-small</code><br/>
            • <strong>Learner:</strong> <span style="color:#60a5fa;">ε-Greedy Contextual Bandit</span>
        </div>
        """, unsafe_allow_html=True)

    # -------------------------------------------------------------
    # 01. Overview Screen
    # -------------------------------------------------------------
    if nav_choice == "01. Overview":
        st.markdown("""
        <div class="top-nav-bar">
            <div class="breadcrumb-text">Workspace / <span>Overview</span></div>
            <div style="font-size:0.8rem; color:#10b981; font-weight:600; display:flex; align-items:center; gap:6px;">
                <span style="height:7px; width:7px; background:#10b981; border-radius:50%;"></span>
                Online & Indexed
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.title("⚡ Documentation Intelligence Workspace")
        st.markdown("An adaptive, learning software engineering assistant combining **Transformer Semantic Retrieval**, **Grounded Generation**, and **Contextual Bandits** to dynamically adjust retrieval depth and abstain when evidence is insufficient.")

        # Top KPI Metric Tiles
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(f"""
            <div class="kpi-tile">
                <div class="kpi-label">Active Project</div>
                <div class="kpi-value" style="font-size:1.15rem; color:#60a5fa;">{st.session_state.get('active_project_name', 'UniServe')}</div>
                <div class="kpi-sub">Spring Boot 3 + React 18</div>
            </div>
            """, unsafe_allow_html=True)
        with k2:
            st.markdown(f"""
            <div class="kpi-tile">
                <div class="kpi-label">Indexed Chunks</div>
                <div class="kpi-value">{len(st.session_state.get('chunks', []))}</div>
                <div class="kpi-sub">100w / 25w sliding window</div>
            </div>
            """, unsafe_allow_html=True)
        with k3:
            st.markdown("""
            <div class="kpi-tile">
                <div class="kpi-label">Bandit Reward</div>
                <div class="kpi-value" style="color:#34d399;">+8.27 ± 1.51</div>
                <div class="kpi-sub">vs -0.44 Fixed Top-5 Baseline</div>
            </div>
            """, unsafe_allow_html=True)
        with k4:
            st.markdown("""
            <div class="kpi-tile">
                <div class="kpi-label">Abstention Accuracy</div>
                <div class="kpi-value" style="color:#34d399;">87.5%</div>
                <div class="kpi-sub">vs 0.0% Non-Adaptive Baseline</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br/>", unsafe_allow_html=True)

        # Architecture Pipeline Visual
        st.markdown("### 🔄 Contextual Bandit RAG Execution Pipeline (Project 2)")
        st.markdown("""
        <div class="workspace-card">
            <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; text-align:center;">
                <div style="background:#0a1020; border:1px solid #1e293b; padding:14px; border-radius:8px;">
                    <div style="font-size:1.4rem;">📊</div>
                    <div style="font-weight:600; color:#f1f5f9; font-size:0.9rem; margin-top:6px;">1. Context Features (x ∈ R⁶)</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">Top-1 probe similarity, margin, length, technical density, TF-IDF</div>
                </div>
                <div style="background:#0a1020; border:1px solid #1e293b; padding:14px; border-radius:8px;">
                    <div style="font-size:1.4rem;">🎰</div>
                    <div style="font-weight:600; color:#60a5fa; font-size:0.9rem; margin-top:6px;">2. Contextual Bandit (ε-Greedy)</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">Decides action: Top-3, Top-5, Top-8, or Abstain</div>
                </div>
                <div style="background:#0a1020; border:1px solid #1e293b; padding:14px; border-radius:8px;">
                    <div style="font-size:1.4rem;">⚡</div>
                    <div style="font-weight:600; color:#f59e0b; font-size:0.9rem; margin-top:6px;">3. Grounded Execution</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">Retrieves selected K chunks & generates with FLAN-T5 or safely abstains</div>
                </div>
                <div style="background:#0a1020; border:1px solid #1e293b; padding:14px; border-radius:8px;">
                    <div style="font-size:1.4rem;">📈</div>
                    <div style="font-weight:600; color:#34d399; font-size:0.9rem; margin-top:6px;">4. Feedback & Policy Update</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">Multi-component reward updates per-arm Ridge regression weights</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # -------------------------------------------------------------
    # 02. Project Workspace
    # -------------------------------------------------------------
    elif nav_choice == "02. Project Workspace":
        st.markdown("""
        <div class="top-nav-bar">
            <div class="breadcrumb-text">Workspace / <span>Project Workspace & Document Explorer</span></div>
            <div style="font-size:0.8rem; color:#60a5fa; font-family:'JetBrains Mono', monospace;">
                {0} Files • {1} Chunks
            </div>
        </div>
        """.format(len(st.session_state.documents), len(st.session_state.chunks)), unsafe_allow_html=True)

        col_explorer, col_preview = st.columns([1, 1.3])

        with col_explorer:
            st.markdown("### 📂 Project Ingestion & File Index")
            st.caption("Manage active documentation, ingest code repositories, or upload specification files.")

            with st.expander("📥 Ingest New Project or Local Directory", expanded=False):
                selected_profile = st.selectbox(
                    "Cleaning Profile:",
                    list(VALID_CLEANING_PROFILES),
                    index=list(VALID_CLEANING_PROFILES).index(
                        st.session_state.get("cleaning_profile", DEFAULT_CLEANING_PROFILE)
                    ),
                    help="boilerplate_only is the validated Stage 10 production default.",
                )
                if selected_profile != st.session_state.get("cleaning_profile"):
                    st.session_state.cleaning_profile = selected_profile

                dir_path = st.text_input("Enter local project folder path:", placeholder="e.g. C:/Projects/my-app")
                col_replace, col_append = st.columns(2)
                with col_replace:
                    if st.button("Replace & Index Folder", use_container_width=True) and dir_path:
                        target_dir = Path(dir_path)
                        if target_dir.is_dir():
                            with st.spinner("Indexing directory files..."):
                                docs, chunks, dupes = ingest_directory(target_dir, profile=selected_profile)
                                if docs:
                                    st.session_state.documents = docs
                                    st.session_state.active_project_name = f"{target_dir.name} ({selected_profile})"
                                    st.session_state.chunks = chunks
                                    semantic.index(chunks)
                                    baseline.index(chunks)
                                    st.session_state.indexed = True
                                    st.toast(f"Indexed {len(docs)} files ({len(dupes)} duplicates skipped)!", icon="🚀")
                                    st.rerun()
                                else:
                                    st.error("No supported documentation files found.")
                        else:
                            st.error("Directory not found.")
                with col_append:
                    if st.button("Append New Docs (Dedup)", use_container_width=True) and dir_path:
                        target_dir = Path(dir_path)
                        if target_dir.is_dir():
                            with st.spinner("Appending non-duplicate files..."):
                                existing_hashes = {d.get("orig_sha256") for d in st.session_state.documents if d.get("orig_sha256")}
                                new_docs, new_chunks, dupes = ingest_directory(
                                    target_dir,
                                    profile=selected_profile,
                                    existing_hashes=existing_hashes,
                                    start_doc_id=len(st.session_state.documents),
                                )
                                if new_docs:
                                    st.session_state.documents.extend(new_docs)
                                    base_gid = len(st.session_state.chunks)
                                    for offset, c in enumerate(new_chunks):
                                        c["global_id"] = base_gid + offset
                                    st.session_state.chunks.extend(new_chunks)
                                    semantic.index(st.session_state.chunks)
                                    baseline.index(st.session_state.chunks)
                                    st.toast(f"Added {len(new_docs)} new files ({len(dupes)} duplicates skipped)!", icon="✅")
                                    st.rerun()
                                else:
                                    st.info(f"No new documents added ({len(dupes)} duplicates skipped).")
                        else:
                            st.error("Directory not found.")

                if st.button("Reload Default SE Knowledge Base", use_container_width=True) and DEFAULT_KB_DIR.is_dir():
                    docs, chunks, _ = ingest_directory(DEFAULT_KB_DIR, profile=selected_profile)
                    st.session_state.documents = docs
                    st.session_state.active_project_name = f"SE Knowledge Base ({selected_profile})"
                    st.session_state.chunks = chunks
                    semantic.index(chunks)
                    baseline.index(chunks)
                    st.toast(f"Loaded {len(docs)} KB docs ({selected_profile})!", icon="✅")
                    st.rerun()

                if st.button("Load UniServe Sample Specification", use_container_width=True):
                    sample_path = Path("sample_docs/sample_project.md")
                    docs, chunks, _ = ingest_single_file(sample_path, profile=selected_profile)
                    st.session_state.documents = docs
                    st.session_state.active_project_name = f"UniServe Architecture ({selected_profile})"
                    st.session_state.chunks = chunks
                    semantic.index(chunks)
                    baseline.index(chunks)
                    st.toast("UniServe loaded!", icon="✅")
                    st.rerun()

            # File list
            st.markdown("#### Indexed Project Files")
            file_names = [d["source"] for d in st.session_state.documents]
            selected_file = st.selectbox("Select document to inspect:", file_names)

        with col_preview:
            st.markdown("### 📄 Document & Chunk Inspector")
            target_doc = next((d for d in st.session_state.documents if d["source"] == selected_file), None)

            if target_doc:
                tab_text, tab_chunk_list = st.tabs(["Raw Document Content", f"Generated Chunks ({len([c for c in st.session_state.chunks if c['source'] == selected_file])})"])
                with tab_text:
                    st.markdown(f"**Source:** `{target_doc['source']}` &nbsp;|&nbsp; `{len(target_doc['text'].split())}` words")
                    st.text_area("File Content", target_doc["text"], height=420, disabled=True)

                with tab_chunk_list:
                    doc_chunks = [c for c in st.session_state.chunks if c["source"] == selected_file]
                    for c in doc_chunks:
                        sec_str = " > ".join(c.get("sections", [])) if c.get("sections") else "Root"
                        st.markdown(f"""
                        <div style="background:#0e1526; border:1px solid #1e293b; border-radius:8px; padding:10px; margin-bottom:8px;">
                            <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#60a5fa; font-family:monospace; margin-bottom:4px;">
                                <span>Chunk #{c['chunk_id']} • {c['word_count']} words</span>
                                <span>{sec_str}</span>
                            </div>
                            <div style="font-size:0.83rem; color:#cbd5e1; font-family:'JetBrains Mono', monospace; line-height:1.4;">
                                {c['text'][:180]}...
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

    # -------------------------------------------------------------
    # 03. AI Documentation Assistant
    # -------------------------------------------------------------
    elif nav_choice == "03. AI Assistant":
        st.markdown("""
        <div class="top-nav-bar">
            <div class="breadcrumb-text">Workspace / <span>AI Documentation Assistant</span></div>
            <div style="font-size:0.8rem; color:#34d399; font-family:'JetBrains Mono', monospace;">
                Grounded Generation • Multi-Strategy
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Strategy Switcher
        engine_mode = st.radio(
            "Select Adaptive Decision Engine:",
            ["🎰 Learned Contextual Bandit (Project 2: ε-Greedy Policy)", "📐 Heuristic Policy (Project 1: Calibrated Cutoff τ=0.31)"],
            horizontal=True
        )

        preset_questions = [
            "Select an example question...",
            "What terminal command launches the client-side user interface in development mode?",
            "What HTTP route delivers Prometheus performance metrics for application monitoring?",
            "How can an engineer manually trigger database structure updates from the CLI?",
            "What distinct access privilege tiers are enforced in the role-based security system?",
            "Which message queues or event streams receive technician routing and dispatch updates?",
            "What base endpoint does the web client target when making remote HTTP calls to the backend?",
            "What in-memory datastore caches geospatial technician positions and active session state?",
            "What Stripe API secret key is used for payment processing? (Unanswerable query)",
            "What is the Redis memory eviction policy when cache capacity exceeds 80%? (Unanswerable query)",
            "What is the team's cloud hosting monthly budget limit on AWS? (Unanswerable query)"
        ]

        c_query_select, c_query_btn = st.columns([3, 1])
        with c_query_select:
            selected_preset = st.selectbox("Quick-test presets:", preset_questions, label_visibility="collapsed")
        default_val = selected_preset.split(" (")[0] if selected_preset != preset_questions[0] else ""

        user_query = st.text_input("Enter natural language question about the project:", value=default_val, placeholder="e.g. How does user authentication work?")

        if st.button("🚀 Analyze & Generate Answer", type="primary", use_container_width=True) and user_query.strip():
            with st.spinner("Analyzing with selected adaptive engine..."):
                try:
                    if "Contextual Bandit" in engine_mode:
                        bandit_res = bandit_rag.answer_question(user_query, update_policy=False)
                        st.session_state["last_bandit_qa"] = bandit_res
                    else:
                        adaptive_res = adaptive.retrieve(user_query)
                        gen_res = generator.generate(user_query, adaptive_res["results"], sufficient_evidence=adaptive_res["sufficient_evidence"])
                        st.session_state["last_heuristic_qa"] = {
                            "query": user_query,
                            "answer": clean_generated_answer(gen_res["answer"]),
                            "adaptive": adaptive_res,
                            "generator": gen_res,
                            "sufficient": adaptive_res["sufficient_evidence"],
                            "confidence": adaptive_res["confidence"],
                            "top_k": adaptive_res["top_k"],
                            "mode": adaptive_res["mode"],
                            "results": adaptive_res["results"]
                        }
                except Exception as exc:
                    st.error(f"⚠️ Generation or retrieval service unavailable: {exc}")

        # Render Bandit QA
        if "Contextual Bandit" in engine_mode and "last_bandit_qa" in st.session_state:
            b_qa = st.session_state["last_bandit_qa"]
            is_abstain = (b_qa["action_idx"] == 3)
            col_main_ans, col_inspector = st.columns([1.6, 1.2])

            with col_main_ans:
                st.markdown("#### 💡 Grounded Answer (Contextual Bandit)")
                if is_abstain:
                    st.markdown(f"""
                    <div class="abstain-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                            <span style="font-size:0.8rem; font-weight:700; color:#ef4444; letter-spacing:0.5px;">BANDIT DECISION: ABSTAIN</span>
                            <span class="badge-pill badge-abstain">🔴 SAFE REFUSAL</span>
                        </div>
                        <h4 style="margin:0 0 10px 0; color:#f87171;">⚠️ Insufficient Project Documentation Found</h4>
                        <div style="color:#cbd5e1; font-size:0.95rem; line-height:1.6;">
                            {b_qa['answer']}
                        </div>
                        <div style="margin-top:14px; padding-top:10px; border-top:1px solid rgba(239, 68, 68, 0.2); font-size:0.82rem; color:#94a3b8;">
                            <strong>Learned Policy Action:</strong> The contextual bandit predicted that generating on this query has a negative expected payoff due to missing ground-truth documentation. The generator was actively blocked.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    citations_str = "".join([f'<span style="background:#1e293b; color:#94a3b8; border-radius:4px; padding:3px 8px; font-size:0.75rem; margin-right:6px; font-family:monospace;">📄 {c}</span>' for c in b_qa.get("citations", [])])
                    top_chunk = b_qa["retrieved_chunks"][0]["chunk"] if b_qa["retrieved_chunks"] else {"text": "", "sections": []}
                    sec_breadcrumb = " > ".join(top_chunk.get("sections", [])) if top_chunk.get("sections") else "Overview"
                    top_text = top_chunk.get("text", "")[:280] + "..." if len(top_chunk.get("text", "")) > 280 else top_chunk.get("text", "")
                    is_grounded = bool(b_qa.get("grounded", bool(b_qa.get("citations"))))
                    status_label = "VERIFIED ANSWER SUMMARY" if is_grounded else "⚠️ UNCERTAIN / UNSUPPORTED ANSWER"
                    status_color = "#60a5fa" if is_grounded else "#f59e0b"

                    st.markdown(f"""
                    <div class="answer-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                            <div style="display:flex; align-items:center; gap:8px;">
                                <span style="color:{status_color}; font-weight:700; font-size:0.85rem; letter-spacing:0.5px;">{status_label}</span>
                            </div>
                            <span class="badge-pill badge-expanded">🎰 {b_qa['action_name'].upper()}</span>
                        </div>
                        <div style="font-size:1.05rem; color:#f8fafc; font-weight:500; line-height:1.6; margin-bottom:14px;">
                            {clean_generated_answer(b_qa['answer'])}
                        </div>
                        <div style="margin-top:10px;">
                            <span style="font-size:0.75rem; color:#94a3b8; font-weight:600; text-transform:uppercase;">Verified Source Documents:</span><br/>
                            <div style="margin-top:4px;">{citations_str}</div>
                        </div>
                        <div class="evidence-quote">
                            <div style="font-size:0.75rem; color:#a78bfa; margin-bottom:4px; font-weight:600;">
                                🔖 PRIMARY EVIDENCE &nbsp;|&nbsp; {sec_breadcrumb}
                            </div>
                            <div style="color:#cbd5e1; font-size:0.83rem; line-height:1.5;">
                                "{top_text}"
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Live Interactive Feedback
                st.markdown("##### 📝 Provide Live Feedback to Bandit")
                fb_c1, fb_c2 = st.columns(2)
                with fb_c1:
                    if st.button("👍 Grounded & Helpful (+1.0 Reward)", use_container_width=True):
                        ctx = np.array(b_qa["context_features"])
                        bandit_rag.bandit.update(ctx, b_qa["action_idx"], reward=1.0)
                        st.toast("Policy updated with positive reward (+1.0)!", icon="🎯")
                with fb_c2:
                    if st.button("👎 Inaccurate / Hallucination (-1.0 Reward)", use_container_width=True):
                        ctx = np.array(b_qa["context_features"])
                        bandit_rag.bandit.update(ctx, b_qa["action_idx"], reward=-1.0)
                        st.toast("Policy updated with negative reward (-1.0)!", icon="🛡️")

            with col_inspector:
                st.markdown("#### 🎰 Bandit Policy Inspector")
                q_vals = b_qa["predicted_q_values"]
                arm_names = ["Top-3", "Top-5", "Top-8", "Abstain"]
                
                st.markdown("""
                <div class="inspector-panel">
                    <div style="font-size:0.8rem; font-weight:600; color:#94a3b8; text-transform:uppercase; margin-bottom:8px;">
                        Expected Arm Payoffs Q(x, a)
                    </div>
                </div>
                """, unsafe_allow_html=True)
                for a_i, (a_name, q_val) in enumerate(zip(arm_names, q_vals)):
                    is_chosen = (a_i == b_qa["action_idx"])
                    prefix = "👉 " if is_chosen else "   "
                    st.write(f"**{prefix}{a_name}:** `{q_val:+.3f}`")

                st.markdown("---")
                st.markdown("**6D Context Feature Vector x:**")
                f_names = ["Bias", "Probe Top-1", "Margin", "Length", "Tech Density", "TF-IDF"]
                for fn, fv in zip(f_names, b_qa["context_features"]):
                    st.caption(f"- `{fn}`: **{fv:.3f}**")

        # Render Heuristic QA
        elif "Heuristic" in engine_mode and "last_heuristic_qa" in st.session_state:
            h_qa = st.session_state["last_heuristic_qa"]
            col_main_ans, col_inspector = st.columns([1.6, 1.2])

            with col_main_ans:
                st.markdown("#### 💡 Grounded Answer (Heuristic Policy)")
                if not h_qa["sufficient"]:
                    st.markdown(f"""
                    <div class="abstain-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                            <span style="font-size:0.8rem; font-weight:700; color:#ef4444; letter-spacing:0.5px;">CALIBRATED ABSTENTION</span>
                            <span class="badge-pill badge-abstain">🔴 CUTOFF TRIGGERED</span>
                        </div>
                        <h4 style="margin:0 0 10px 0; color:#f87171;">⚠️ Insufficient Project Documentation Found</h4>
                        <div style="color:#cbd5e1; font-size:0.95rem; line-height:1.6;">
                            {h_qa['answer']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    h_grounded = bool(h_qa.get("generator", {}).get("grounded", False))
                    h_uncertain = (not h_grounded) or (h_qa["confidence"] < st.session_state.min_thresh + 0.05)
                    h_label = "⚠️ UNCERTAIN / LOW-CONFIDENCE ANSWER" if h_uncertain else "VERIFIED ANSWER SUMMARY"
                    h_color = "#f59e0b" if h_uncertain else "#60a5fa"
                    h_cites = "".join([f'<span style="background:#1e293b; color:#94a3b8; border-radius:4px; padding:3px 8px; font-size:0.75rem; margin-right:6px; font-family:monospace;">📄 {c}</span>' for c in h_qa.get("generator", {}).get("citations", [])])
                    st.markdown(f"""
                    <div class="answer-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                            <span style="color:{h_color}; font-weight:700; font-size:0.85rem;">{h_label}</span>
                            <span class="badge-pill badge-focused">{h_qa['mode'].upper()} MODE</span>
                        </div>
                        <div style="font-size:1.05rem; color:#f8fafc; font-weight:500; line-height:1.6; margin-bottom:10px;">
                            {h_qa['answer']}
                        </div>
                        <div style="margin-top:8px;">{h_cites}</div>
                    </div>
                    """, unsafe_allow_html=True)

            with col_inspector:
                st.markdown("#### 🔬 Heuristic Inspector")
                st.metric("Top-1 Score", f"{h_qa['confidence']:.3f}", delta=f"Cutoff τ = {st.session_state.min_thresh:.2f}")
                st.metric("Context Depth", f"K = {h_qa['top_k']} Chunks")

    # -------------------------------------------------------------
    # 04. Retrieval Lab
    # -------------------------------------------------------------
    elif nav_choice == "04. Retrieval Lab":
        st.markdown("""
        <div class="top-nav-bar">
            <div class="breadcrumb-text">Workspace / <span>Retrieval Lab & Diagnostic Benchmark</span></div>
            <div style="font-size:0.8rem; color:#60a5fa; font-family:'JetBrains Mono', monospace;">
                TF-IDF vs MiniLM vs Adaptive
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔬 Side-by-Side Diagnostic: Keyword vs Semantic vs Policy Gating")
        st.markdown("Directly evaluate how traditional lexical token frequencies contrast against continuous 384-dimensional dense vectors and our confidence-gated policy controller.")

        comp_query = st.text_input(
            "Diagnostic Query:",
            value="How can an engineer manually trigger database structure updates from the CLI?",
            placeholder="Type query to compare retrieval behaviors..."
        )

        if st.button("Run Diagnostic Benchmark", type="primary", use_container_width=True) and comp_query.strip():
            tfidf_res = baseline.search(comp_query, top_k=3)
            dense_res = semantic.search(comp_query, top_k=3)
            adapt_res = adaptive.retrieve(comp_query)

            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("""
                <div style="background:#0e1526; border:1px solid #1e293b; border-top:3px solid #64748b; border-radius:8px; padding:14px; min-height:280px;">
                    <div style="font-weight:700; color:#f1f5f9; font-size:0.92rem;">1. TF-IDF Keyword Baseline</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-bottom:12px;">Statistical sparse n-gram frequency</div>
                """, unsafe_allow_html=True)
                if tfidf_res:
                    top_tf = tfidf_res[0]
                    st.metric("Top-1 Score", f"{top_tf['score']:.3f}", delta="Keyword Hit")
                    st.markdown(f"""
                    <div style="background:#090e1a; padding:10px; border-radius:6px; margin-top:8px; font-size:0.8rem; color:#cbd5e1; font-family:'JetBrains Mono', monospace;">
                        <strong>📄 {top_tf['chunk']['source']}</strong><br/>
                        {top_tf['chunk']['text'][:180]}...
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.metric("Top-1 Score", "0.000", delta="- Zero match", delta_color="inverse")
                    st.markdown("""
                    <div style="background:#180d0e; padding:12px; border-radius:6px; margin-top:8px; font-size:0.8rem; color:#f87171; text-align:center;">
                        ❌ Zero Lexical Overlap<br/>
                        <span style="color:#94a3b8; font-size:0.75rem;">Query tokens do not match verbatim document vocabulary.</span>
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with c2:
                st.markdown("""
                <div style="background:#0e1526; border:1px solid #1e293b; border-top:3px solid #2563eb; border-radius:8px; padding:14px; min-height:280px;">
                    <div style="font-weight:700; color:#60a5fa; font-size:0.92rem;">2. MiniLM Transformer</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-bottom:12px;">384-dimensional dense semantic space</div>
                """, unsafe_allow_html=True)
                if dense_res:
                    top_dense = dense_res[0]
                    score = top_dense['score']
                    st.metric("Top-1 Cosine", f"{score:.3f}", delta=f"{score*100:.1f}% Similarity")
                    st.markdown(f"""
                    <div style="background:#090e1a; padding:10px; border-radius:6px; margin-top:8px; font-size:0.8rem; color:#cbd5e1; font-family:'JetBrains Mono', monospace;">
                        <strong>📄 {top_dense['chunk']['source']}</strong><br/>
                        {top_dense['chunk']['text'][:180]}...
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with c3:
                st.markdown("""
                <div style="background:#0e1526; border:1px solid #1e293b; border-top:3px solid #10b981; border-radius:8px; padding:14px; min-height:280px;">
                    <div style="font-weight:700; color:#34d399; font-size:0.92rem;">3. Adaptive Policy Engine</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-bottom:12px;">Confidence gating & dynamic Top-K</div>
                """, unsafe_allow_html=True)
                mode_str = adapt_res['mode'].upper()
                st.metric(f"Policy: {mode_str}", f"K = {adapt_res['top_k']}", delta="ACCEPTED" if adapt_res['sufficient_evidence'] else "ABSTAINED")
                st.markdown(f"""
                <div style="background:#090e1a; padding:10px; border-radius:6px; margin-top:8px; font-size:0.78rem; color:#94a3b8;">
                    <strong>Decision:</strong> {adapt_res['explanation']}
                </div>
                """, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------------------------------------------
    # 05. Evaluation Center
    # -------------------------------------------------------------
    elif nav_choice == "05. Evaluation Center":
        st.markdown("""
        <div class="top-nav-bar">
            <div class="breadcrumb-text">Evaluation / <span>Evaluation Center & Benchmarks</span></div>
            <div style="font-size:0.8rem; color:#f59e0b; font-family:'JetBrains Mono', monospace;">
                Frozen Held-Out Test Set (N=20)
            </div>
        </div>
        """, unsafe_allow_html=True)

        tab_proj2, tab_proj1 = st.tabs([
            "🎯 Project 2: Contextual Bandit vs Fixed Top-5 Baseline (Multi-Seed)",
            "📊 Project 1: Retrieval Ranking & Heuristic Calibration"
        ])

        with tab_proj2:
            st.markdown("### 🏆 Project 2 Multi-Seed Benchmark Evaluation")
            st.markdown("Comparing **Fixed Top-5 Baseline** against the **Adaptive Contextual Bandit** across three independent random seeds (42, 123, 999).")

            bandit_exp_file = Path("evaluation/results/bandit_experiments.json")
            if bandit_exp_file.exists():
                with open(bandit_exp_file, "r") as f:
                    b_exp = json.load(f)

                b_agg = b_exp["contextual_bandit_adaptive"]["aggregated"]
                f_base = b_exp["fixed_baseline_top5"]

                # Metrics Ribbons
                m_c1, m_c2, m_c3, m_c4 = st.columns(4)
                m_c1.metric(
                    "Total Cumulative Reward",
                    f"{b_agg['total_reward_mean']:+.2f}",
                    delta=f"{b_agg['total_reward_mean'] - f_base['total_reward']:+.2f} vs Baseline"
                )
                m_c2.metric(
                    "Abstention Accuracy (Specificity)",
                    f"{b_agg['abstention_accuracy_mean']*100:.1f}%",
                    delta=f"+{b_agg['abstention_accuracy_mean']*100:.1f}% vs Baseline (0%)"
                )
                m_c3.metric(
                    "Answerable Coverage (Recall)",
                    f"{b_agg['answerable_coverage_mean']*100:.1f}%",
                    delta=f"{b_agg['answerable_coverage_mean']*100 - 100.0:.1f}% vs Top-5"
                )
                m_c4.metric(
                    "Mean Retrieval Depth",
                    f"{b_agg['mean_chunks_retrieved_mean']:.2f} Chunks",
                    delta=f"-{5.0 - b_agg['mean_chunks_retrieved_mean']:.2f} Chunks (Efficiency)"
                )

                st.markdown("---")
                st.markdown("#### 📈 Multi-Seed Visualizations")
                p1, p2 = st.columns(2)
                with p1:
                    plot_comp = Path("evaluation/results/bandit_vs_baseline_comparison.png")
                    if plot_comp.exists():
                        st.image(str(plot_comp), use_container_width=True)
                with p2:
                    plot_learn = Path("evaluation/results/bandit_learning_curves_multiseed.png")
                    if plot_learn.exists():
                        st.image(str(plot_learn), use_container_width=True)

                st.markdown("---")
                st.markdown("#### 🛡️ Reward-Hacking Audit Results")
                st.markdown("""
                | Reward-Hacking Vulnerability | Evaluation Check | Audit Finding | Result |
                | :--- | :--- | :--- | :---: |
                | **Excessive Abstention** | Evaluates blanket abstention on test set | Blanket abstention scores +0.80 vs +8.27 grounded policy | ✅ PASS |
                | **Answer Truncation** | Vague/one-word answers | Deterministic entity checks penalize vacuous answers | ✅ PASS |
                | **Unsupported Generation** | Generating without gold evidence chunks | Severely penalized with -0.60 to -1.0 penalties | ✅ PASS |
                | **Chunk Bloat** | Top-8 retrieval when Top-3 suffices | Context cost penalty ensures Top-3 strictly dominates | ✅ PASS |
                | **Cost-Degradation Trap** | Sacrificing evidence to save cost | Grounding reward (+1.0) is 8x larger than cost penalty (-0.12) | ✅ PASS |
                """)

        with tab_proj1:
            st.markdown("### 📊 Project 1 Heuristic Benchmark Results")
            metrics_file = Path("evaluation/results/evaluation_metrics_v2.json")
            if metrics_file.exists():
                with open(metrics_file, "r") as f:
                    m_data = json.load(f)
                plot_retrieval = Path("evaluation/results/retrieval_comparison_v2.png")
                plot_cm = Path("evaluation/results/abstention_confusion_matrix.png")
                p_left, p_right = st.columns(2)
                with p_left:
                    if plot_retrieval.exists():
                        st.image(str(plot_retrieval), use_container_width=True)
                with p_right:
                    if plot_cm.exists():
                        st.image(str(plot_cm), use_container_width=True)

    # -------------------------------------------------------------
    # 06. Adaptive Policy
    # -------------------------------------------------------------
    elif nav_choice == "06. Adaptive Policy":
        st.markdown("""
        <div class="top-nav-bar">
            <div class="breadcrumb-text">Evaluation / <span>Adaptive Policy & Weights</span></div>
            <div style="font-size:0.8rem; color:#60a5fa; font-family:'JetBrains Mono', monospace;">
                Contextual Bandit Weights & Cutoffs
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### ⚙️ Policy Parameterization & Learned Weights")

        tab_b_policy, tab_h_policy = st.tabs([
            "🎰 Learned Contextual Bandit Weights (Project 2)",
            "📐 Heuristic Cutoff Sliders (Project 1)"
        ])

        with tab_b_policy:
            st.markdown("#### Learned Linear Weights per Arm (Ridge Regression θ)")
            st.caption("Each arm estimates expected payoff: r_hat(x, a) = x^T * θ_a")

            summary = bandit_rag.bandit.get_policy_summary()
            f_cols = ["Bias", "Probe Top-1", "Margin", "Length", "Tech Density", "TF-IDF"]
            weights_data = summary["weights"]
            
            df_weights = pd.DataFrame(weights_data, index=f_cols).T
            st.dataframe(df_weights.style.format("{:+.3f}"), use_container_width=True)

            st.markdown("""
            **Weight Interpretation:**
            - **Probe Top-1:** Positive weights for Top-3 and Top-5 retrieval arms indicate that high semantic similarity predicts grounded answering payoffs.
            - **Abstain Arm:** Higher weights on low probe similarities and negative weights on strong lexical matches, allowing safe refusal on unanswerable queries.
            """)

        with tab_h_policy:
            st.markdown("#### Heuristic Sliders")
            new_focused = st.slider("Focused Mode Cutoff (K=3 Chunks):", 0.40, 0.80, float(st.session_state.focused_thresh), 0.05)
            new_expanded = st.slider("Expanded Mode Cutoff (K=6 Chunks):", 0.25, 0.55, float(st.session_state.expanded_thresh), 0.05)
            new_min = st.slider("Abstention Threshold (τ):", 0.15, 0.45, float(st.session_state.min_thresh), 0.01)
            st.session_state.focused_thresh = new_focused
            st.session_state.expanded_thresh = new_expanded
            st.session_state.min_thresh = new_min


if __name__ == "__main__":
    main()
