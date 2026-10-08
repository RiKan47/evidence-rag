"""FlashRAG SequentialPipeline backed by CPU-local Hugging Face generation."""

from __future__ import annotations

import contextlib
import sys
import threading

from .retrieval import Hit

GENERATOR_MODEL = "google/flan-t5-small"
GENERATOR_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"


class LocalGenerator:
    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        torch.set_num_threads(2)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            GENERATOR_MODEL, revision=GENERATOR_REVISION, trust_remote_code=False
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            GENERATOR_MODEL,
            revision=GENERATOR_REVISION,
            trust_remote_code=False,
            use_safetensors=True,
        ).eval()

    def generate(self, prompts: list[str]) -> list[str]:
        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)


class FixedRetriever:
    def __init__(self, hits: list[Hit]):
        self.documents = [
            {"id": h.chunk.id, "contents": h.chunk.text, "document_id": h.chunk.document_id}
            for h in hits
        ]

    def batch_search(self, questions: list[str]) -> list[list[dict]]:
        # The workbench owns retrieval; FlashRAG owns the retrieval→prompt→generation flow.
        return [self.documents for _ in questions]


class BudgetPrompt:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.truncated = False

    def get_string(self, question=None, retrieval_result=None, **kwargs):
        context = "\n".join(d["contents"] for d in (retrieval_result or []))
        prompt = (
            "Answer the question using only the context. If the context does not "
            "answer it, say unknown.\nQuestion: " + question + "\nContext: " + context
        )
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        self.truncated = len(ids) > 510
        # Reserve room for special tokens and retain the question before context.
        return self.tokenizer.decode(ids[:510], skip_special_tokens=True)


class FlashBackend:
    def __init__(self):
        # Lazy imports keep the basic demo free of FlashRAG's model dependencies.
        from flashrag.pipeline import SequentialPipeline

        self.pipeline_class = SequentialPipeline
        self.generator = LocalGenerator()
        self.lock = threading.Lock()
        self.config = {
            "device": "cpu",
            "dataset_name": "evidence-rag",
            "save_dir": ".",
            "save_metric_score": False,
            "save_intermediate_data": False,
            "metrics": [],
            "save_retrieval_cache": False,
            "use_fid": False,
            "refiner_name": None,
        }

    def answer(self, question: str, hits: list[Hit]) -> tuple[str, bool]:
        from flashrag.dataset import Dataset
        from flashrag.dataset.dataset import Item

        with self.lock, contextlib.redirect_stdout(sys.stderr):
            prompt = BudgetPrompt(self.generator.tokenizer)
            pipeline = self.pipeline_class(
                self.config,
                prompt_template=prompt,
                retriever=FixedRetriever(hits),
                generator=self.generator,
            )
            # Gold answers and evidence labels are deliberately absent.
            dataset = Dataset(
                config=self.config, data=[Item({"id": "request", "question": question})]
            )
            result = pipeline.run(dataset, do_eval=False)
            return result.pred[0], prompt.truncated
