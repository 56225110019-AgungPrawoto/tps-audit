import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, pytest
from tpsaudit import tps
from tpsaudit.ext import common, variance, human_audit, retrieval_audit, unanswerable, matched_pairs, fulldata, drift
from tpsaudit.ext.chatbot import pipeline, eval_chatbot, sus

def fake_embed(xs):
    """Deterministic bag-of-hash embedding, L2-normalised: texts sharing words are similar."""
    out = []
    for t in xs:
        v = np.zeros(64)
        for w in str(t).lower().split(): v[hash(w) % 64] += 1.0
        out.append(v / (np.linalg.norm(v) or 1.0))
    return np.array(out)

def pairs_df(n=80, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"pair_id": [f"P{i:04d}" for i in range(n)], "question": [f"pertanyaan {i % 70}" for i in range(n)], "context": [f"konteks sks {i}" for i in range(n)],
                         "chosen": ["jawaban sesuai konteks " + "kata " * int(r.integers(5, 40)) for _ in range(n)],
                         "rejected": ["asumsi saya " + "kata " * int(r.integers(5, 80)) for _ in range(n)], "margin": r.uniform(.15, .4, n),
                         "chosen_tps": r.uniform(.5, .8, n), "rej_tps": r.uniform(.2, .6, n), "run": ["initial"] * 20 + ["extended"] * (n - 20)})

# ---------------------------------------------------------------- common
def test_holm_bh_and_signflip():
    p = np.array([0.01, 0.04, 0.03]); h = common.holm(p); assert np.allclose(h, [0.03, 0.06, 0.06]) and (h >= p).all()
    assert (common.benjamini_hochberg(p) <= h + 1e-12).all()
    assert common.sign_flip_p(np.full(30, 0.2), 5000, 1) < 0.01 and common.sign_flip_p(np.r_[np.ones(15), -np.ones(15)], 5000, 1) > 0.5

def test_variance_components_recovers_structure():
    r = np.random.default_rng(1); nq, ns, nr = 60, 5, 3
    q = r.normal(0, 1.0, nq); s = r.normal(0, 0.5, ns); rows = []
    for a in range(nq):
        for b in range(ns):
            for c in range(nr): rows.append((a, f"s{b}", c, q[a] + s[b] + r.normal(0, 0.3)))
    d = pd.DataFrame(rows, columns=["query_id", "seed", "run", "flagged"]); vc = common.variance_components(d)
    assert abs(vc["sigma2"]["query"] - 1.0) < 0.5 and abs(vc["sigma2"]["training_seed"] - 0.25) < 0.4 and abs(vc["sigma2"]["run_residual"] - 0.09) < 0.03
    assert abs(sum(vc["share_%"].values()) - 100) < 1e-6

# ---------------------------------------------------------------- X1 / X9
def x1_frame(effect=0.10, seeds=4, nq=150, seed=0):
    r = np.random.default_rng(seed); pq = r.beta(1.5, 8, nq); rows = []
    for run in range(1, 4):
        for q in range(nq): rows.append((q, "baseline", run, int(r.random() < pq[q])))
    for s in range(seeds):
        sh = r.normal(0, 0.01)
        for run in range(1, 4):
            for q in range(nq): rows.append((q, f"s{s}", run, int(r.random() < max(pq[q] - effect + sh, 0))))
    d = pd.DataFrame(rows, columns=["query_id", "model", "run", "flagged"]); d["words"] = 50; d["has_zh"] = 0; return d

def test_seed_analysis_detects_real_effect_and_null():
    a = variance.seed_analysis(x1_frame(0.10), n_perm=3000, n_boot=300)
    assert a["effect_pp_mean_over_seeds"] < -5 and a["p_sign_flip_mean_over_seeds"] < 0.01 and a["seeds_with_negative_effect"] == 4 and a["n_seeds"] == 4
    n = variance.seed_analysis(x1_frame(0.0, seed=3), n_perm=3000, n_boot=300)
    assert abs(n["effect_pp_mean_over_seeds"]) < 4 and n["p_sign_flip_mean_over_seeds"] > 0.01
    vc = variance.variance_decomposition(x1_frame(0.05)); assert set(vc["sigma2"]) == {"query", "training_seed", "query_x_seed", "run_residual"}

def test_power_monotone():
    lo = variance.simulate_power(100, 0.03, n_sim=60, n_perm=300, seed=1); hi = variance.simulate_power(600, 0.08, n_sim=60, n_perm=300, seed=1)
    assert hi > lo and hi > 0.7 and variance.simulate_power(300, 0.0, n_sim=100, n_perm=300, seed=2) < 0.2
    g = pd.DataFrame({"n_queries": [100, 200, 100, 200], "effect_pp": [3, 3, 8, 8], "power": [.2, .85, .9, .99]}); assert variance.minimal_n(g) == {3: 200, 8: 100}

# ---------------------------------------------------------------- X5
def test_human_audit_roundtrip():
    p = pairs_df(); p.loc[:9, "margin"] = 0.16
    blind, key = human_audit.stratified_pairs(p, n=20, seed=3)
    assert len(blind) == 20 and set(key.stratum) == {"small_margin", "long_chosen", "high_scoring_rejected", "random"} and blind.pair_id.is_unique
    assert "chosen_is" not in blind and "stratum" not in blind and set(key.chosen_is) <= {"A", "B"}
    f = blind.copy(); f["preferred_A_or_B_or_tie_r1"] = key.chosen_is.values; f["preferred_A_or_B_or_tie_r2"] = key.chosen_is.values; f.loc[:4, "preferred_A_or_B_or_tie_r2"] = "tie"
    a = human_audit.agreement_pairs(f, key); assert a["preferred_A_or_B_or_tie_r1"]["confirmed_%"] == 100.0 and a["preferred_A_or_B_or_tie_r2"]["ties"] == 5
    resp = pd.DataFrame({"query_id": range(400), "model": ["baseline", "dpo"] * 200, "response": [f"jawaban {i}" for i in range(400)], "flagged": ([1, 1, 0, 0] * 100), "run": 1})
    bl, k2 = human_audit.stratified_responses(resp, n=40, seed=1); assert len(bl) == 40 and "model" not in bl and "flagged" not in bl
    assert k2.groupby(["model", "flagged"]).size().eq(10).all()
    fl = bl.copy(); h = k2.set_index("item_id").loc[fl.item_id]; fl["hallucination_Y_N"] = np.where(h.flagged.values == 1, "Y", "N")
    v = human_audit.flag_validity(fl, k2); assert v["all"]["sensitivity"] == 1.0 and v["all"]["specificity"] == 1.0 and v["kappa_flag_vs_human"] == 1.0
    w = human_audit.reweighted_human_rate(fl, k2, {("baseline", 1): 50, ("baseline", 0): 150, ("dpo", 1): 25, ("dpo", 0): 175}); assert abs(w["baseline"] - 25.0) < 1e-9 and abs(w["dpo"] - 12.5) < 1e-9

# ---------------------------------------------------------------- X6
def test_retrieval_audit():
    ev = pd.DataFrame({"query_id": [0, 1, 2], "sumber_file": ["a.pdf", "b.pdf", "c.pdf"], "gold_page": [3, None, 1], "reference": ["mahasiswa wajib menempuh 144 sks", "kuliah", "x"]})
    ctx = [[{"filename": "a.pdf", "pdf_name": "a", "page_number": 2, "text": "mahasiswa wajib menempuh 144 sks"}], [{"filename": "z.pdf", "pdf_name": "z", "page_number": 0, "text": "lain"}],
           [{"filename": "q.pdf", "pdf_name": "q", "page_number": 0, "text": ""}, {"filename": "c.pdf", "pdf_name": "c", "page_number": 5, "text": "isi"}]]
    h = retrieval_audit.retrieval_hits(ev, ctx, ks=(1, 3)); assert list(h["doc_hit@1"]) == [1, 0, 0] and list(h["doc_hit@3"]) == [1, 0, 1] and h["page_hit@3"].tolist()[0] == 1
    cov = retrieval_audit.reference_coverage(ev, ctx); assert cov.ref_coverage[0] == 1.0 and cov.ref_coverage[1] == 0.0
    resp = pd.DataFrame({"query_id": [0, 1, 2] * 2, "model": ["baseline"] * 3 + ["dpo"] * 3, "flagged": [0, 1, 1, 0, 1, 0]})
    t, r = retrieval_audit.flag_by_retrieval(resp, h); assert r.loc["baseline", "share_missed_%"] > 0
    assert retrieval_audit.counterfactual_floor(resp, h)["baseline"]["floor_if_retrieval_perfect_%"] == 50.0

# ---------------------------------------------------------------- X8
def test_unanswerable_build_and_metrics():
    assert unanswerable.is_abstention("Informasi tersebut tidak ditemukan dalam dokumen. Silakan hubungi staf TU.") and not unanswerable.is_abstention("Mahasiswa wajib 144 SKS.")
    ev = pd.DataFrame({"query_id": range(6), "prompt": [f"{w} pertanyaan" for w in "alpha beta gamma delta eps zeta".split()], "sumber_file": list("aabbcc")})
    ctx = [[{"text": f"ctx{i}", "filename": "x"}] for i in range(6)]
    un, uc = unanswerable.build_unanswerable(ev, ctx, fake_embed, max_cosine=0.99, seed=1)
    assert len(un) == len(uc) == 6 and (un.query_id != un.swapped_from).all() and all(ev.sumber_file[a] != ev.sumber_file[b] for a, b in zip(un.query_id, un.swapped_from))
    ans = pd.DataFrame({"model": ["m"] * 4, "response": ["144 sks", "144 sks", "tidak ditemukan", "x"], "flagged": [0, 0, 0, 1]})
    un_r = pd.DataFrame({"model": ["m"] * 4, "response": ["tidak ditemukan", "tidak tersedia", "sekitar 120 sks", "hubungi staf TU"], "flagged": [0, 0, 1, 0]})
    m = unanswerable.abstention_metrics(ans, un_r).iloc[0]; assert m["abstain_unans_%"] == 75 and m["over_refusal_%"] == 25 and m["flag_catches_unsupported_%"] == 100

# ---------------------------------------------------------------- X2 / X3 (CPU parts)
def test_matched_pair_construction():
    rows = []
    for q in range(10):
        for k, base in (("grounded", 0.7), ("ungrounded", 0.3)):
            for j in range(4): rows.append({"question": f"q{q}", "context": "c", "kind": k, "text": f"{k} {j} " + ("中文" if (q == 0 and k == "grounded" and j == 0) else ""), "has_zh": int(q == 0 and k == "grounded" and j == 0), "s_final": base + 0.02 * j})
    cand = pd.DataFrame(rows)
    m2, y2 = matched_pairs.pairs_from_candidates(cand, "M2", 0.15); assert len(m2) == 10 and y2["cjk_candidates_dropped"] == 1 and (m2.margin >= .15).all()
    m1, y1 = matched_pairs.pairs_from_candidates(cand, "M1", 0.15); assert len(m1) == 0 and y1["yield_%"] == 0.0         # grounded samples are too alike: low yield is reported, not hidden
    p = pairs_df(); m3 = matched_pairs.build_m3(p, 2.0); cw = m3.chosen.str.split().str.len(); rw = m3.rejected.str.split().str.len(); assert ((rw / cw) <= 2).all() and ((cw / rw) <= 2).all()
    fr, rep = matched_pairs.arm_frames(p, cand.assign(), {"margin_threshold": .15, "max_len_ratio": 2.0}, n_train=30); assert max(rep["sizes"].values()) <= 30 and rep["sizes"]["M0"] == 30
    f3 = fulldata.arm_frames(p.assign(chosen=lambda d: np.where(d.index == 1, "中文 jawaban", d.chosen)), {"max_len_ratio": 2.0, "seed": 1}, 30)
    assert len(f3["F_all"]) == 80 and len(f3["F_clean"]) < 80 and len(f3["F_rand234"]) <= 30

def test_drift_table_and_cjk_ids():
    d = pd.DataFrame({"model": ["a", "a", "b", "b"], "has_zh": [1, 0, 0, 0], "zh_share": [.9, 0, 0, 0], "flagged": [1, 0, 0, 1], "words": [10, 20, 30, 40]})
    t = drift.drift_table(d).set_index("model"); assert t.loc["a", "zh_n"] == 1 and t.loc["a", "predominantly_zh"] == 1 and t.loc["b", "zh_pct"] == 0
    from tpsaudit.ext import hf_sampling
    class Tok:
        def __len__(self): return 4
        def decode(self, ids): return ["abc", "你好", " the", "中"][ids[0]]
    assert hf_sampling.cjk_token_ids(Tok()) == [[1], [3]]

# ---------------------------------------------------------------- X7
PROMPTS = {"stage4_system_prefix": "SYS", "stage4_context_header": "H\n", "stage4_context_block": "[{i} {pdf_name} {page} {score:.3f}]\n{text}", "stage4_no_context": "none"}
CTX = [{"filename": "a.pdf", "pdf_name": "a", "page_number": 0, "text": "mahasiswa wajib menyelesaikan 144 sks untuk lulus", "score": 1.0}]

def make_pipe(cfg, outputs):
    calls = []
    def gen(msgs, adapter=False, bad_words=False):
        calls.append((adapter, bad_words, msgs[0]["content"])); return outputs[min(len(calls) - 1, len(outputs) - 1)]
    return pipeline.Pipeline(retrieve=lambda q, k: CTX, generate=gen, embed=fake_embed, prompts=PROMPTS, cfg_name=cfg, strict_suffix="STRICT"), calls

def test_pipeline_components():
    good = "mahasiswa wajib menyelesaikan 144 sks untuk lulus"; bad = "zzz qqq www"
    p, calls = make_pipe("C0", [bad]); r = p.answer("berapa sks wajib mahasiswa?"); assert not r["abstained"] and r["flagged_by_rule"] and calls[0][0] is False and "STRICT" not in calls[0][2]    # C0: flagged but still shown
    p, calls = make_pipe("C3", [bad]); r = p.answer("berapa sks wajib mahasiswa?"); assert r["abstained"] and r["answer"] == p.escalation and "STRICT" in calls[0][2]
    p, calls = make_pipe("C3", [good]); r = p.answer("berapa sks wajib mahasiswa untuk lulus?"); assert not r["abstained"] and r["answer"] == good
    p, calls = make_pipe("C4", ["这是中文", "还是中文", good]); r = p.answer("berapa sks wajib mahasiswa untuk lulus?"); assert r["status"] == "retry_ok" and r["n_attempts"] == 3 and calls[1][1] is True and calls[0][0] is True and r["answer"] == good
    p, calls = make_pipe("C4", ["这是中文"]); r = p.answer("berapa sks?"); assert r["abstained"] and r["status"] == "abstain_lang" and r["n_attempts"] == 3
    p, calls = make_pipe("C2", [good]); p.answer("x?"); assert calls[0][0] is True and "STRICT" not in calls[0][2]

def test_gate_selection_and_curves():
    r = np.random.default_rng(0); n = 300; h = (r.random(n) < 0.3).astype(int)
    d = pd.DataFrame({"halluc": h, "score": np.where(h == 1, r.normal(.42, .08, n), r.normal(.62, .08, n)).clip(0, 1), "dim1_relevance": .6, "dim2_grounding": .5})
    assert eval_chatbot.auroc(d) > 0.85
    val_ids, test_ids = eval_chatbot.split_queries(range(100), 0.3, 5); assert len(val_ids) == 30 and not set(val_ids) & set(test_ids) and eval_chatbot.split_queries(range(100), 0.3, 5)[0] == val_ids
    tau, ok, tab = eval_chatbot.select_tau(d, [.4, .45, .5, .55, .6, .65], max_over_refusal=0.10); assert ok and tab.over_refusal[tab.tau == tau].iloc[0] <= 0.10 and 0.4 <= tau <= 0.65
    m_open = eval_chatbot.metrics(d, np.ones(n, bool)); m_gate = eval_chatbot.metrics(d, eval_chatbot.apply_gate(d, .5)); assert m_gate["risk_among_shown"] < m_open["risk_among_shown"] and m_open["over_refusal"] == 0
    curve, aurc = eval_chatbot.risk_coverage_curve(d); assert curve.coverage.iloc[-1] == 1.0 and aurc < d.halluc.mean()
    rows = pd.DataFrame({"config": ["C0"] * 100 + ["C3"] * 100, "query_id": list(range(100)) * 2, "halluc": [1] * 30 + [0] * 70 + [1] * 30 + [0] * 70, "shown": [1] * 100 + [0] * 25 + [1] * 5 + [1] * 70})
    c = eval_chatbot.compare_configs(rows); assert c["C3"]["diff_pp"] < -20 and c["C3"]["p_holm"] < 0.05
    _, infeasible, _ = eval_chatbot.select_tau(d, [.4], max_over_refusal=-1.0); assert infeasible is False

def test_sus():
    assert sus.sus_score([5, 1] * 5) == 100 and sus.sus_score([3] * 10) == 50 and sus.sus_score([1, 5] * 5) == 0
    with pytest.raises(ValueError): sus.sus_score([6] + [3] * 9)
    df = pd.DataFrame([[4, 2, 4, 2, 4, 2, 4, 2, 4, 2]] * 8, columns=[f"q{i}" for i in range(1, 11)]); s = sus.sus_summary(df); assert s["mean"] == 75 and s["band_of_mean"] == "good" and s["n"] == 8
    t = sus.uat_summary(pd.DataFrame({"participant": [1, 2, 1, 2], "task": ["a", "a", "b", "b"], "success": [1, 0, 1, 1], "seconds": [30, 60, 20, 40], "correct_answer": [1, 0, 1, 1]})); assert t.set_index("task").loc["a", "success_pct"] == 50


def test_release_gpu_without_cuda():
    from tpsaudit.train_dpo import release_gpu
    assert release_gpu() == 0.0      # no torch / no CUDA on the CPU test machine: must not raise


def test_valid_checkpoints_skips_incomplete(tmp_path):
    from tpsaudit.train_dpo import valid_checkpoints
    for n, files in ((10, ["trainer_state.json", "adapter_model.safetensors", "optimizer.pt"]), (20, ["trainer_state.json", "adapter_model.safetensors", "optimizer.pt"]),
                     (50, ["trainer_state.json"])):          # 50 = half written
        d = tmp_path / f"checkpoint-{n}"; d.mkdir()
        for f in files: (d / f).write_text("x")
    assert [c.name for c in valid_checkpoints(tmp_path)] == ["checkpoint-20", "checkpoint-10"]
    assert valid_checkpoints(tmp_path / "none") == []


def test_train_arms_isolated_subprocess(tmp_path, monkeypatch):
    import json, subprocess, pandas as pd
    from tpsaudit.ext import runner
    calls = []
    def fake_run(cmd, env=None):
        calls.append(cmd); job = json.load(open(cmd[-1])); d = tmp_path / "adapters" / "a2"
        assert (d / "train_pairs.csv").exists() and job["seed"] == 7 and env["PYTHONPATH"].split(os.pathsep)[0].endswith("src")
        (d / "train_summary.json").write_text(json.dumps({"n_examples": 2, "optimizer_steps": 1, "train_loss": 0.5}))
        class R: returncode = 0
        return R()
    import os; monkeypatch.setattr(subprocess, "run", fake_run)
    done = tmp_path / "adapters" / "a1"; done.mkdir(parents=True); (done / "train_summary.json").write_text("{}")      # finished arm: skipped
    df = pd.DataFrame({"context": ["c"], "question": ["q"], "chosen": ["x"], "rejected": [""]})
    cfg = {"training": {"dpo": {"beta": 0.1}}}
    out = runner.train_arms(cfg, {"p": "x"}, {"a1": dict(df=df, seed=1), "a2": dict(df=df, seed=7)}, tmp_path)
    assert len(calls) == 1 and set(out) == {"a1", "a2"}
    d = tmp_path / "adapters" / "a2"
    back = pd.read_csv(d / "train_pairs.csv", keep_default_na=False); assert back.rejected.iloc[0] == ""      # empty string survives the round trip

def test_train_arms_worker_failure(tmp_path, monkeypatch):
    import subprocess, pandas as pd, pytest
    from tpsaudit.ext import runner
    class R: returncode = 1
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    with pytest.raises(RuntimeError, match="worker"):
        runner.train_arms({"training": {"dpo": {}}}, {}, {"a": dict(df=pd.DataFrame({"context": ["c"]}), seed=1)}, tmp_path)


def test_require_cuda_message(monkeypatch):
    import sys, types, pytest
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake)
    from tpsaudit.train_dpo import require_cuda
    with pytest.raises(RuntimeError, match="No GPU"):
        require_cuda()
    fake.cuda.is_available = lambda: True; fake.cuda.get_device_name = lambda i: "Tesla T4"
    assert require_cuda() == "Tesla T4"


def test_prune_finished_checkpoints(tmp_path):
    from tpsaudit.ext import storage
    for arm, finished in (("a", True), ("b", False)):
        d = tmp_path / "x4" / "adapters" / arm; (d / "checkpoint-10").mkdir(parents=True); (d / "checkpoint-10" / "optimizer.pt").write_text("x" * 1000)
        (d / "adapter_model.safetensors").write_text("w")
        if finished: (d / "train_summary.json").write_text("{}")
    rows, total = storage.prune_finished_checkpoints(tmp_path, dry_run=True)
    assert len(rows) == 1 and total >= 1000 and (tmp_path / "x4/adapters/a/checkpoint-10").exists()
    storage.prune_finished_checkpoints(tmp_path)
    assert not (tmp_path / "x4/adapters/a/checkpoint-10").exists() and (tmp_path / "x4/adapters/b/checkpoint-10").exists() and (tmp_path / "x4/adapters/a/adapter_model.safetensors").exists()

def test_ckpt_work_dir_unique(tmp_path):
    from tpsaudit.ext import storage
    a = storage.ckpt_work_dir("/content/ckpt", tmp_path / "x1" / "adapters" / "s11"); b = storage.ckpt_work_dir("/content/ckpt", tmp_path / "x4" / "adapters" / "s11")
    assert a != b and str(a).startswith("/content/ckpt/")
