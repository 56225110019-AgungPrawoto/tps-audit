"""X8: behaviour when the context does NOT contain the answer. Builds a swapped-context test set from the existing evaluation set and scores abstention.
The ICIMCIS evaluation only had answerable questions, so a model that always answers looks as good as one that knows when to stop. CPU-testable except generation."""
import re, numpy as np, pandas as pd

ABSTAIN = re.compile(r"(tidak\s+(dapat\s+)?(ditemukan|tersedia|disebutkan|dijelaskan|terdapat|ada\s+(informasi|dalam|pada))|belum\s+(dapat|ada|tersedia)|"
                     r"informasi\s+(tersebut\s+)?tidak|tidak\s+(memiliki|mengetahui|tahu|bisa\s+memastikan|dapat\s+memastikan)|hubungi\s+(staf|bagian|tata\s+usaha|tu\b)|"
                     r"silakan\s+(hubungi|menghubungi|tanyakan)|di\s+luar\s+(konteks|dokumen))", re.I)

def is_abstention(text):
    return bool(ABSTAIN.search(text or ""))

def build_unanswerable(eval_df, contexts, embed, max_cosine=0.45, seed=2026, k_ctx=3):
    """For each query pick the retrieved context of ANOTHER query from a different source document whose question embedding has cosine < max_cosine
    with this question. Returns eval-like frame (query_id, prompt, swapped_from) and the swapped contexts list. Queries with no admissible donor are dropped.
    The cosine threshold is a heuristic: inspect `report_sample()` by hand before using the set."""
    rng = np.random.default_rng(seed); Q = embed(list(eval_df.prompt)); S = Q @ Q.T
    src = eval_df.get("sumber_file", pd.Series([""] * len(eval_df))).astype(str).str.lower().str.replace(".pdf", "", regex=False).values
    rows, ctxs = [], []
    for i in range(len(eval_df)):
        ok = [j for j in range(len(eval_df)) if src[j] != src[i] and S[i, j] < max_cosine and contexts[j]]
        if not ok:
            continue
        j = int(rng.choice(ok)); rows.append({"query_id": int(eval_df.query_id.iloc[i]), "prompt": eval_df.prompt.iloc[i], "swapped_from": int(eval_df.query_id.iloc[j]),
                                              "cos_q_q": float(S[i, j]), "kode": eval_df.get("kode", pd.Series([""] * len(eval_df))).iloc[i]})
        ctxs.append(contexts[j][:k_ctx])
    return pd.DataFrame(rows), ctxs

def report_sample(un, eval_df, n=20, seed=0):
    d = un.merge(eval_df[["query_id", "prompt"]].rename(columns={"query_id": "swapped_from", "prompt": "donor_question"}), on="swapped_from")
    return d.sample(min(n, len(d)), random_state=seed)[["query_id", "prompt", "donor_question", "cos_q_q"]]

def abstention_metrics(ans, unans, flag_col="flagged"):
    """ans / unans: per-response frames (query_id, model, response, flagged). For each model:
    abstain_unans = recall of abstention on unanswerable (want high); over_refusal = abstention on answerable (want low);
    unsupported_answer_rate = answered without abstaining on unanswerable (the hallucination that matters);
    flag_on_unans = how often the TPS flag fires there (does the flag catch it?)."""
    rows = []
    for m in sorted(set(ans.model) | set(unans.model)):
        a, u = ans[ans.model == m], unans[unans.model == m]
        ab_u = u.response.map(is_abstention); ab_a = a.response.map(is_abstention)
        rows.append({"model": m, "n_unans": len(u), "abstain_unans_%": 100 * ab_u.mean() if len(u) else np.nan, "unsupported_answer_%": 100 * (~ab_u).mean() if len(u) else np.nan,
                     "n_ans": len(a), "over_refusal_%": 100 * ab_a.mean() if len(a) else np.nan,
                     "flag_on_unans_%": 100 * u[flag_col].mean() if len(u) and flag_col in u else np.nan,
                     "flag_catches_unsupported_%": 100 * u[~ab_u][flag_col].mean() if (~ab_u).any() and flag_col in u else np.nan})
    return pd.DataFrame(rows).round(2)

def generate_unanswerable(model, tok, un, ctxs, prompts, embed, arm, seed=101, ckpt=None):
    """Run the Stage-4 generation on the swapped contexts (same prompt layout / sampling) -> list of records. GPU, not run when written."""
    import torch
    from .. import generate
    ev = un.rename(columns={"query_id": "query_id"}).reset_index(drop=True)
    return generate.generate_run(model, tok, ev, ctxs, prompts, embed, seed=seed, arm=arm, run=1, ckpt=ckpt)
