"""Stage 8B: Controlled Prompt and Context Ablation Study on dev_kb.json (N=60).
Isolates individual changes on google/flan-t5-small with identical Hybrid RRF retrieval (tau=0.42):
  A: Original Prompt V1 + Original Context + 1024 tokens (Baseline)
  B: Original Prompt V1 + Cleaned Context + 1024 tokens
  C: Revised Prompt Wording (Question first) + Original Context + 1024 tokens
  D: Original Prompt V1 + Numbered Evidence Formatting + 1024 tokens
  E: Combined best individually supported changes + 1024 tokens
  F: Original Prompt V1 + Original Context + 512 tokens
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root_dir = Path(__file__).resolve().parent.parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
os.chdir(root_dir)

from evaluation.knowledge_base.ingest_kb import ingest_knowledge_base
from evaluation.knowledge_base.evaluate_kb import rrf_search
from src.bandit_v2 import RAGRewardFunctionV2, normalize_markdown_text


def clean_chunk_text(text: str) -> str:
    """Strip provenance metadata blockquotes, HTML nav boilerplate, and Markdown link noise."""
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s == "---":
            continue
        if s.startswith("> **Source URL:**") or s.startswith("> **License") or s.startswith("> **Fetched:**"):
            continue
        if any(nav in s for nav in ["Skip to main content", "Suggested Searches", "Reading mode Table of contents", "View PDF HTML"]):
            continue
        lines.append(s)
    cleaned = " ".join(lines)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", cleaned).strip()


def build_ablation_prompt(
    tokenizer,
    question: str,
    retrieved_chunks: list,
    max_input_tokens: int,
    clean_context: bool = False,
    revised_wording: bool = False,
    numbered_format: bool = False,
) -> tuple:
    if revised_wording:
        header = (
            "Answer the software engineering question concisely and directly using ONLY the documentation below. "
            "Do not repeat URLs or section headers.\n"
            "If the documentation does not contain the answer, say that the documentation does not provide enough information.\n\n"
            f"Question: {question}\n\n"
            "Documentation:\n"
        )
        footer = "\n\nAnswer:"
    else:
        header = (
            "Answer the software engineering question using ONLY the supplied documentation.\n"
            "If the documentation does not contain the answer, say that the documentation does not provide enough information.\n"
            "Do not invent file names, functions, commands, or configurations.\n\n"
            "Documentation:\n"
        )
        footer = f"\n\nQuestion: {question}\n\nAnswer:"

    fixed_tokens = len(tokenizer.encode(header + footer, add_special_tokens=True))
    budget = max(0, max_input_tokens - fixed_tokens)

    parts = []
    citations = []
    used = 0
    sep_toks = len(tokenizer.encode("\n\n", add_special_tokens=False))

    for i, item in enumerate(retrieved_chunks):
        chunk = item.get("chunk", item)
        source = chunk.get("source", "unknown")
        chunk_id = chunk.get("chunk_id", i)
        raw_text = chunk.get("text", "")
        text = clean_chunk_text(raw_text) if clean_context else raw_text

        if numbered_format:
            prefix = f"Evidence [{i+1}] ({source}, Section {chunk_id}): "
        else:
            prefix = f"Source: {source} (Section {chunk_id}):\n"

        part = prefix + text
        p_toks = tokenizer.encode(part, add_special_tokens=False)
        need_sep = sep_toks if parts else 0

        if used + need_sep + len(p_toks) <= budget:
            parts.append(part)
            used += need_sep + len(p_toks)
            if source not in citations:
                citations.append(source)
        else:
            rem = budget - used - need_sep
            pref_toks = tokenizer.encode(prefix, add_special_tokens=False)
            if rem >= len(pref_toks) + 16:
                allowed = rem - len(pref_toks)
                t_toks = tokenizer.encode(text, add_special_tokens=False)[:allowed]
                trunc = tokenizer.decode(t_toks, skip_special_tokens=True).strip()
                if trunc:
                    parts.append(prefix + trunc)
                    if source not in citations:
                        citations.append(source)
            break

    prompt = f"{header}" + "\n\n".join(parts) + f"{footer}"
    tok_count = len(tokenizer.encode(prompt, add_special_tokens=True))
    return prompt, citations, len(parts), tok_count


def compute_prf(prediction: str, reference: str) -> tuple:
    def tok(s):
        return re.findall(r"\w+", normalize_markdown_text(s))
    p_toks, r_toks = tok(prediction), tok(reference)
    if not p_toks or not r_toks:
        return 0.0, 0.0, 0.0
    common = sum(min(p_toks.count(t), r_toks.count(t)) for t in set(p_toks) & set(r_toks))
    if common == 0:
        return 0.0, 0.0, 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return float(prec), float(rec), float(2 * prec * rec / (prec + rec))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--e-flags", nargs="*", default=[], help="Flags for Config E, e.g. clean_context revised_wording numbered_format")
    args = parser.parse_args()

    out_dir = Path("evaluation/knowledge_base/generator_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)

    _, _, tfidf, semantic = ingest_knowledge_base()
    dev_qs = json.loads(Path("evaluation/knowledge_base/dev_kb.json").read_text(encoding="utf-8"))["questions"]
    tau = 0.42

    # Precompute identical retrieval across all configurations
    precomputed = []
    for q_item in dev_qs:
        q = q_item["question"]
        top1 = semantic.search(q, top_k=1)
        conf = top1[0]["score"] if top1 else 0.0
        sufficient = conf >= tau
        k = 3 if conf >= 0.55 else (5 if conf >= 0.38 else 8)
        retrieved = rrf_search(q, tfidf, semantic, top_k=k) if sufficient else []
        precomputed.append((q_item, sufficient, retrieved))

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small", local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small", local_files_only=True).to("cpu")
    model.eval()

    configs = [
        ("A_baseline", {"max_input_tokens": 1024, "clean_context": False, "revised_wording": False, "numbered_format": False}),
        ("B_clean_context_only", {"max_input_tokens": 1024, "clean_context": True, "revised_wording": False, "numbered_format": False}),
        ("C_prompt_wording_only", {"max_input_tokens": 1024, "clean_context": False, "revised_wording": True, "numbered_format": False}),
        ("D_evidence_format_only", {"max_input_tokens": 1024, "clean_context": False, "revised_wording": False, "numbered_format": True}),
        ("F_budget_512_only", {"max_input_tokens": 512, "clean_context": False, "revised_wording": False, "numbered_format": False}),
    ]
    if args.e_flags:
        e_cfg = {
            "max_input_tokens": 1024,
            "clean_context": ("clean_context" in args.e_flags),
            "revised_wording": ("revised_wording" in args.e_flags),
            "numbered_format": ("numbered_format" in args.e_flags),
        }
        configs.append(("E_combined", e_cfg))

    all_records = []
    summaries = {}

    for label, cfg in configs:
        print(f"\nRunning {label} ({cfg})...", flush=True)
        torch.manual_seed(42)
        records = []
        for q_item, sufficient, retrieved in precomputed:
            t0 = time.perf_counter()
            if not sufficient or not retrieved:
                prompt = ""
                cits = []
                inc = 0
                in_toks = 0
                ans_txt = "The documentation does not provide enough information to answer this question."
                out_toks = 0
            else:
                prompt, cits, inc, in_toks = build_ablation_prompt(tokenizer, q_item["question"], retrieved, **cfg)
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=cfg["max_input_tokens"]).to("cpu")
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=150,
                        num_beams=2,
                        early_stopping=True,
                        repetition_penalty=1.2,
                    )
                out_toks = int(outputs.shape[1])
                ans_txt = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
                if not ans_txt:
                    ans_txt = "The documentation does not provide enough information."
            lat_ms = (time.perf_counter() - t0) * 1000.0

            abstained = not sufficient
            if q_item["answerable"] and not abstained:
                ret_sources = {r["chunk"]["source"].replace("\\", "/") for r in retrieved}
                src_hit = 1.0 if any(s in ret_sources for s in q_item["gold_source"]) else 0.0
                ret_text = normalize_markdown_text(" ".join(r["chunk"]["text"] for r in retrieved))
                ev_hits = sum(1 for ev in q_item["gold_evidence"] if normalize_markdown_text(ev) in ret_text)
                grounding = 0.5 * src_hit + 0.5 * (ev_hits / len(q_item["gold_evidence"]))
                det_acc = RAGRewardFunctionV2.deterministic_answer_check(ans_txt, q_item["gold_evidence"])
                prec, rec, f1 = compute_prf(ans_txt, q_item["expected_answer"])
                unsupported = (grounding == 0.0)
            elif not q_item["answerable"] and not abstained:
                grounding, det_acc, prec, rec, f1, unsupported = 0.0, 0.0, 0.0, 0.0, 0.0, True
            else:
                grounding = 1.0 if not q_item["answerable"] else 0.0
                det_acc = 1.0 if not q_item["answerable"] else 0.0
                prec = rec = f1 = 1.0 if not q_item["answerable"] else 0.0
                unsupported = False

            records.append({
                "id": q_item["id"],
                "category": q_item["category"],
                "question_type": q_item["question_type"],
                "question": q_item["question"],
                "answerable": q_item["answerable"],
                "config": label,
                "abstained": abstained,
                "k_retrieved": len(retrieved),
                "chunks_included": inc,
                "input_tokens": in_toks,
                "output_tokens": out_toks,
                "grounding_score": grounding,
                "deterministic_accuracy": det_acc,
                "token_precision": prec,
                "token_recall": rec,
                "token_f1": f1,
                "unsupported": unsupported,
                "generation_latency_ms": lat_ms,
                "generated_answer": ans_txt,
                "expected_answer": q_item["expected_answer"],
                "exact_prompt": prompt,
            })

        all_records.extend(records)
        df_c = pd.DataFrame(records)
        ans = df_c[df_c["answerable"] == True]
        unans = df_c[df_c["answerable"] == False]
        ansd = df_c[df_c["abstained"] == False]
        ans_ansd = ans[ans["abstained"] == False]

        summaries[label] = {
            "settings": cfg,
            "answerable_coverage": float((~ans["abstained"]).mean()),
            "coverage_num_den": f"{int((~ans['abstained']).sum())}/{len(ans)}",
            "abstention_accuracy": float(unans["abstained"].mean()),
            "abstention_num_den": f"{int(unans['abstained'].sum())}/{len(unans)}",
            "evidence_grounding_answered": float(ans_ansd["grounding_score"].mean()),
            "deterministic_accuracy_answered": float(ans_ansd["deterministic_accuracy"].mean()),
            "token_precision_answered": float(ans_ansd["token_precision"].mean()),
            "token_recall_answered": float(ans_ansd["token_recall"].mean()),
            "token_f1_answered": float(ans_ansd["token_f1"].mean()),
            "unsupported_over_answered": float(ansd["unsupported"].mean()),
            "unsupported_answered_num_den": f"{int(ansd['unsupported'].sum())}/{len(ansd)}",
            "unsupported_over_all": float(df_c["unsupported"].mean()),
            "unsupported_all_num_den": f"{int(df_c['unsupported'].sum())}/{len(df_c)}",
            "mean_chunks_included": float(ansd["chunks_included"].mean()),
            "mean_input_tokens": float(ansd["input_tokens"].mean()),
            "mean_output_tokens": float(ansd["output_tokens"].mean()),
            "mean_generation_latency_ms": float(df_c["generation_latency_ms"].mean()),
        }
        print(
            f"  Det={summaries[label]['deterministic_accuracy_answered']*100:.1f}% | "
            f"P/R/F1={summaries[label]['token_precision_answered']:.3f}/{summaries[label]['token_recall_answered']:.3f}/{summaries[label]['token_f1_answered']:.3f} | "
            f"Inc={summaries[label]['mean_chunks_included']:.2f} | InTok={summaries[label]['mean_input_tokens']:.1f} | Lat={summaries[label]['mean_generation_latency_ms']:.1f}ms",
            flush=True,
        )

    pd.DataFrame(all_records).to_csv(out_dir / "ablation_dev_predictions.csv", index=False)
    (out_dir / "ablation_results.json").write_text(
        json.dumps({
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dataset": "evaluation/knowledge_base/dev_kb.json",
            "model": "google/flan-t5-small",
            "retrieval": "Adaptive Hybrid RRF (tau=0.42)",
            "summaries": summaries,
        }, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

