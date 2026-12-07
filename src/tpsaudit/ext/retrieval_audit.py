"""X6: how much of the 'hallucination' is a retrieval failure? Needs eval_df (with `sumber_file`, optional `gold_page`) and the stored retrieval contexts. CPU only."""
import re, numpy as np, pandas as pd
from .. import tps

def _norm(s): return re.sub(r"\.pdf$", "", str(s).strip().lower())

def retrieval_hits(eval_df, contexts, ks=(1, 3, 6)):
    """Document-level hit@k (gold `sumber_file` among the top-k retrieved files) and, if `gold_page` exists, page-level hit@k.
    contexts[i] = ordered list of {filename, pdf_name, page_number, text, score} for eval_df row i."""
    rows = []
    for i, r in enumerate(eval_df.itertuples()):
        ctx = contexts[i] if i < len(contexts) else []
        gold = _norm(getattr(r, "sumber_file", "")); gp = getattr(r, "gold_page", None)
        files = [_norm(c.get("filename") or c.get("pdf_name", "")) for c in ctx]; pages = [c.get("page_number") for c in ctx]
        row = {"query_id": r.query_id, "n_retrieved": len(ctx)}
        for k in ks:
            row[f"doc_hit@{k}"] = int(bool(gold) and any(f == gold or gold in f or f in gold for f in files[:k] if f))
            if gp is not None and pd.notna(gp) and str(gp) != "":
                row[f"page_hit@{k}"] = int(any((f == gold or gold in f) and p is not None and (int(p) + 1 == int(gp) or int(p) == int(gp)) for f, p in zip(files[:k], pages[:k])))
        rows.append(row)
    return pd.DataFrame(rows)

def reference_coverage(eval_df, contexts, k=3):
    """Share of the reference answer's content tokens (tps.tokenize_for_lexical) that appears in the retrieved text: a model-free proxy for
    'the answer is available in the context' that does not need page labels."""
    out = []
    for i, r in enumerate(eval_df.itertuples()):
        text = " ".join(c.get("text", "") for c in (contexts[i] if i < len(contexts) else [])[:k])
        ref = tps.tokenize_for_lexical(getattr(r, "reference", "")); ctx = tps.tokenize_for_lexical(text)
        out.append({"query_id": r.query_id, "ref_tokens": len(ref), "ref_coverage": len(ref & ctx) / len(ref) if ref else np.nan})
    return pd.DataFrame(out)

def flag_by_retrieval(resp, hits, col="doc_hit@3"):
    """Flag rate for queries whose gold document was / was not retrieved, per model; Mantel-Haenszel is not needed (retrieval is shared by both models)."""
    d = resp.merge(hits[["query_id", col]], on="query_id")
    t = d.groupby(["model", col]).flagged.agg(rate_pct=lambda x: 100 * x.mean(), n="size").round(2).reset_index()
    ret = d.groupby("model").apply(lambda g: pd.Series({"rate_if_retrieved_%": 100 * g[g[col] == 1].flagged.mean(), "rate_if_missed_%": 100 * g[g[col] == 0].flagged.mean(),
                                                         "share_missed_%": 100 * (g[col] == 0).mean(), "share_of_flags_on_missed_%": 100 * g[g.flagged == 1][col].eq(0).mean()}), include_groups=False)
    return t, ret

def counterfactual_floor(resp, hits, col="doc_hit@3"):
    """If every retrieval miss were fixed and those answers were as good as the retrieved ones: flag rate floor = rate among hits."""
    d = resp.merge(hits[["query_id", col]], on="query_id")
    return {m: {"observed_%": 100 * g.flagged.mean(), "floor_if_retrieval_perfect_%": 100 * g[g[col] == 1].flagged.mean()} for m, g in d.groupby("model")}
