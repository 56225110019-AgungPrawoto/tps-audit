"""X7: the TU FASILKOM chatbot as ONE pipeline with switchable components, so each component's contribution can be measured.
All model access is injected (retrieve / generate / embed) -> the control flow is unit-tested without a GPU.

 retrieve(query, k) -> list of {filename,pdf_name,page_number,text,score}
 generate(messages, adapter, bad_words) -> str          (adapter: None = base model)
 embed(list[str]) -> L2-normalised ndarray

Configurations (cumulative where it makes sense; C3/C4 add the *answer gate*):
 C0 base + RAG                      (the plain system of the papers)
 C1 base + RAG + strict prompt      (prompt-only baseline: is DPO needed at all?)
 C2 DPO  + RAG
 C3 base + strict + gate            (inference-time control without training)
 C4 DPO  + strict + gate + CJK guard  (full system)
The gate reuses the TPS of the evaluation (tps.eval_score) on the *generated answer*: low score / low relevance / low grounding => do not show the answer, escalate to staff.
"""
from dataclasses import dataclass, field
import time
from ... import tps, generate, audit

CONFIGS = {"C0": dict(adapter=False, strict=False, gate=False, guard=False), "C1": dict(adapter=False, strict=True, gate=False, guard=False),
           "C2": dict(adapter=True, strict=False, gate=False, guard=False), "C3": dict(adapter=False, strict=True, gate=True, guard=False),
           "C4": dict(adapter=True, strict=True, gate=True, guard=True)}

@dataclass
class Gate:
    tau_score: float = 0.50
    tau_grounding: float = 0.20
    tau_relevance: float = 0.35
    def reasons(self, response, score, details, has_context):
        r = []
        if not response or len(response.strip()) < 5: r.append("empty")
        if score is None or score < self.tau_score: r.append("score")
        if details.get("dim1_relevance", 1.0) < self.tau_relevance: r.append("relevance")
        if has_context and details.get("dim2_grounding", 1.0) < self.tau_grounding: r.append("grounding")
        return r

@dataclass
class Pipeline:
    retrieve: callable
    generate: callable
    embed: callable
    prompts: dict
    cfg_name: str = "C0"
    top_k: int = 3
    gate: Gate = field(default_factory=Gate)
    strict_suffix: str = ""
    escalation: str = "Informasi ini belum dapat dipastikan dari dokumen yang tersedia. Silakan hubungi staf Tata Usaha FASILKOM."
    guard_retries: int = 2

    def messages(self, contexts, query, strict):
        m = generate.build_messages(self.prompts, contexts, query)
        if strict:
            m[0]["content"] += "\n\n" + self.strict_suffix
        return m

    def answer(self, query, contexts=None):
        c = CONFIGS[self.cfg_name]; t0 = time.time()
        ctx = contexts if contexts is not None else self.retrieve(query, self.top_k)
        msgs = self.messages(ctx, query, c["strict"]); attempts = 0; status = "ok"
        text = self.generate(msgs, adapter=c["adapter"], bad_words=False); attempts += 1
        if c["guard"] and audit.has_zh(text):                # language guard: regenerate with CJK tokens banned, then give up
            status = "abstain_lang"
            for _ in range(self.guard_retries):
                text = self.generate(msgs, adapter=c["adapter"], bad_words=True); attempts += 1
                if not audit.has_zh(text):
                    status = "retry_ok"; break
        score, det = tps.eval_score(text, query, ctx, self.embed)
        reasons = self.gate.reasons(text, score, det, bool(ctx))
        shown, abstained = text, False
        if status == "abstain_lang" or (c["gate"] and reasons):
            shown, abstained = self.escalation, True
        return {"query": query, "answer": shown, "raw_answer": text, "abstained": abstained, "status": status, "gate_reasons": "|".join(reasons),
                "score": score, **det, "flagged_by_rule": bool(reasons), "n_attempts": attempts, "latency_s": round(time.time() - t0, 3),
                "sources": [(x.get("pdf_name"), x.get("page_number")) for x in ctx], "config": self.cfg_name}
