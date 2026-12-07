"""Real components for the chatbot: ColPali + Qdrant retriever and an HF generator with the DPO adapter. GPU / network code: NOT run when written.
Payload keys follow Stage 1/4 (`file`, `pdf_name`, `page_number`); page text is read from the PDF with PyMuPDF as in Stage 4 (VERIFY on first run)."""
import os, numpy as np
from ... import tps
from .. import hf_sampling

class ColPaliQdrantRetriever:
    def __init__(self, qdrant_url, qdrant_key, collection, pdf_dir, model_id="vidore/colpali-v1.3-hf", max_chars=1200, device="cuda"):
        import torch
        from qdrant_client import QdrantClient
        from transformers import ColPaliForRetrieval, ColPaliProcessor
        self.q = QdrantClient(url=qdrant_url, api_key=qdrant_key); self.col = collection; self.pdf_dir = pdf_dir; self.max_chars = max_chars
        self.proc = ColPaliProcessor.from_pretrained(model_id)
        self.model = ColPaliForRetrieval.from_pretrained(model_id, torch_dtype=torch.float16, device_map=device).eval(); self._torch = torch
    def _page_text(self, pdf_name, page):
        import fitz
        with fitz.open(os.path.join(self.pdf_dir, f"{pdf_name}.pdf")) as d:
            return d.load_page(page).get_text("text").strip()
    def __call__(self, query, k=3):
        t = self._torch
        with t.no_grad():
            b = self.proc(text=[query], return_tensors="pt").to(self.model.device)
            emb = self.model(**b).embeddings[0].float().cpu().numpy()
        res = self.q.query_points(collection_name=self.col, query=emb.tolist(), limit=k, with_payload=True).points
        out = []
        for h in res:
            p = h.payload or {}; pdf = p.get("pdf_name", ""); pg = p.get("page_number")
            try: txt = self._page_text(pdf, int(pg))[:self.max_chars]
            except Exception: txt = ""
            out.append({"filename": p.get("file", ""), "pdf_name": pdf, "page_number": pg, "score": float(h.score), "text": txt})
        return out

class HFGenerator:
    """One loaded base model; adapter=True switches the DPO adapter on, False runs the plain base model (adapter disabled)."""
    def __init__(self, base_id, adapter_path, hf_token=None, temperature=0.4, top_p=0.9, max_new_tokens=200):
        from ...generate import load_base_with_adapters
        self.model, self.tok = load_base_with_adapters(base_id, {"dpo": adapter_path} if adapter_path else {}, hf_token)
        self.kw = dict(temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens); self._bad = None
    def __call__(self, messages, adapter=False, bad_words=False):
        if bad_words and self._bad is None:
            self._bad = hf_sampling.cjk_token_ids(self.tok)
        kw = dict(self.kw, bad_words_ids=self._bad if bad_words else None)
        if adapter and hasattr(self.model, "set_adapter"):
            self.model.set_adapter("dpo"); return hf_sampling.sample(self.model, self.tok, messages, **kw)[0]
        if hasattr(self.model, "disable_adapter"):
            with self.model.disable_adapter():
                return hf_sampling.sample(self.model, self.tok, messages, **kw)[0]
        return hf_sampling.sample(self.model, self.tok, messages, **kw)[0]
