"""Thin HF sampling helpers shared by X2, X4, X7, X8: n samples per prompt, CJK-banning (guarded decoding). GPU code: NOT run on a GPU when written."""
import re
from .. import audit

def cjk_token_ids(tok):
    """Ids of every vocabulary entry that decodes to text containing a CJK ideograph (audit.ZH range). Used as `bad_words_ids`.
    Takes a few seconds for the 152k Qwen vocabulary; cache the result."""
    ids = []
    for i in range(len(tok)):
        try:
            s = tok.decode([i])
        except Exception:
            continue
        if audit.ZH.search(s):
            ids.append([i])
    return ids

def _eos(tok):
    eos = [tok.eos_token_id]; im = tok.convert_tokens_to_ids("<|im_end|>")
    if im is not None and im != tok.unk_token_id and im not in eos:
        eos.append(im)
    return eos

def sample(model, tok, messages, n=1, temperature=0.7, top_p=0.9, max_new_tokens=350, repetition_penalty=1.1,
           input_max_length=2048, bad_words_ids=None, seed=None):
    """n sampled completions for ONE chat prompt (list of {role, content}). Returns list[str]."""
    import torch
    if seed is not None:
        torch.manual_seed(seed)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt", truncation=True, max_length=input_max_length).to(model.device)
    kw = dict(max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
              num_return_sequences=n, eos_token_id=_eos(tok), pad_token_id=tok.eos_token_id)
    if bad_words_ids:
        kw["bad_words_ids"] = bad_words_ids
    with torch.no_grad():
        out = model.generate(**inp, **kw)
    k = inp.input_ids.shape[1]
    res = [tok.decode(o[k:], skip_special_tokens=True).strip() for o in out]
    del inp, out
    return res

def guarded(model, tok, messages, bad_ids, max_retries=2, abstain_text=None, **kw):
    """Generate; if the answer contains CJK, regenerate (up to max_retries) with all CJK tokens banned; if it still does, return abstain_text.
    Returns (text, attempts, status) with status in {'ok','retry_ok','abstain'}."""
    t = sample(model, tok, messages, **kw)[0]
    if not audit.has_zh(t):
        return t, 1, "ok"
    for a in range(1, max_retries + 1):
        t = sample(model, tok, messages, bad_words_ids=bad_ids, **kw)[0]
        if not audit.has_zh(t):
            return t, 1 + a, "retry_ok"
    return abstain_text, 1 + max_retries, "abstain"
