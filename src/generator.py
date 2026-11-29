"""Pretrained Transformer Generator.
Uses google/flan-t5-small to generate grounded answers with citations.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class AnswerGenerator:
    """Pretrained Seq2Seq LM answer generator grounded on retrieved documentation."""
    
    def __init__(self, model_name="google/flan-t5-small", device="cpu", max_input_tokens=1024):
        self.model_name = model_name
        self.device = device
        self.max_input_tokens = max_input_tokens
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True).to(device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        self.model.eval()

    def build_prompt(self, question, retrieved_chunks):
        """Construct a deterministic prompt that always preserves the instructions and full question,
        fitting ranked evidence chunks within `self.max_input_tokens`.

        Returns:
            tuple: (prompt_str, citations_list, chunks_included_count, token_count)
        """
        header = (
            "Answer the software engineering question using ONLY the supplied documentation.\n"
            "If the documentation does not contain the answer, say that the documentation does not provide enough information.\n"
            "Do not invent file names, functions, commands, or configurations.\n\n"
            "Documentation:\n"
        )
        footer = f"\n\nQuestion: {question}\n\nAnswer:"

        fixed_tokens = len(self.tokenizer.encode(header + footer, add_special_tokens=True))
        evidence_budget = max(0, self.max_input_tokens - fixed_tokens)

        context_parts = []
        citations = []
        used_tokens = 0
        sep_tokens = len(self.tokenizer.encode("\n\n", add_special_tokens=False))

        for i, chunk_item in enumerate(retrieved_chunks):
            chunk = chunk_item.get("chunk", chunk_item)
            source = chunk.get("source", "unknown")
            chunk_id = chunk.get("chunk_id", i)
            prefix = f"Source: {source} (Section {chunk_id}):\n"
            text = chunk.get("text", "")
            part = prefix + text

            needed_sep = sep_tokens if context_parts else 0
            part_tokens = self.tokenizer.encode(part, add_special_tokens=False)

            if used_tokens + needed_sep + len(part_tokens) <= evidence_budget:
                context_parts.append(part)
                used_tokens += needed_sep + len(part_tokens)
                if source not in citations:
                    citations.append(source)
            else:
                remaining = evidence_budget - used_tokens - needed_sep
                prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
                # Include a truncated boundary chunk only if meaningful text (>= 16 tokens) fits
                if remaining >= len(prefix_tokens) + 16:
                    allowed_text_tokens = remaining - len(prefix_tokens)
                    text_tokens = self.tokenizer.encode(text, add_special_tokens=False)[:allowed_text_tokens]
                    truncated_text = self.tokenizer.decode(text_tokens, skip_special_tokens=True).strip()
                    if truncated_text:
                        context_parts.append(prefix + truncated_text)
                        if source not in citations:
                            citations.append(source)
                break

        context = "\n\n".join(context_parts)
        prompt = f"{header}{context}{footer}"
        total_tokens = len(self.tokenizer.encode(prompt, add_special_tokens=True))
        return prompt, citations, len(context_parts), total_tokens

    def generate(self, question, retrieved_chunks, sufficient_evidence=True):
        """Generate an answer grounded in retrieved chunks.
        
        Args:
            question: Developer query string.
            retrieved_chunks: List of retrieved chunk dictionaries.
            sufficient_evidence: Boolean flag indicating if retrieval confidence was met.
            
        Returns:
            dict containing:
                - answer: str generated answer
                - citations: list of source document names actually included
                - grounded: bool indicating if answer was grounded on documents
                - chunks_included: int number of evidence chunks included in prompt
                - prompt_tokens: int input token count
        """
        if not sufficient_evidence or not retrieved_chunks:
            return {
                "answer": "The documentation does not provide enough information to answer this question.",
                "citations": [],
                "grounded": False,
                "chunks_included": 0,
                "prompt_tokens": 0,
            }

        prompt, citations, chunks_included, prompt_tokens = self.build_prompt(question, retrieved_chunks)

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                num_beams=2,
                early_stopping=True,
                repetition_penalty=1.2
            )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        if not answer:
            answer = "The documentation does not provide enough information."

        return {
            "answer": answer,
            "citations": citations,
            "grounded": True,
            "chunks_included": chunks_included,
            "prompt_tokens": prompt_tokens,
        }
