"""Minimal demo UI for the TU FASILKOM chatbot (UAT). Usage in Colab: from tpsaudit.ext.chatbot.app_gradio import launch; launch(pipeline)
Shows the answer, the sources (document + page), whether it was escalated, and logs every interaction to a CSV (no personal data: no name / NIM field)."""
import csv, os, time

def launch(pipe, log_path="uat_log.csv", share=True):
    import gradio as gr
    new = not os.path.exists(log_path)
    f = open(log_path, "a", newline="", encoding="utf8"); w = csv.writer(f)
    if new: w.writerow(["ts", "query", "answer", "abstained", "score", "sources", "latency_s", "feedback"])
    def ask(q, hist):
        r = pipe.answer(q); src = "; ".join(f"{p} hal. {int(g) + 1 if g is not None else '?'}" for p, g in r["sources"])
        msg = r["answer"] + (f"\n\nSumber: {src}" if not r["abstained"] and src else "")
        w.writerow([time.time(), q, r["answer"], r["abstained"], r["score"], src, r["latency_s"], ""]); f.flush(); return msg
    gr.ChatInterface(ask, title="Asisten TU FASILKOM (prototipe penelitian)",
                     description="Jawaban dihasilkan dari dokumen akademik resmi. Jika tidak yakin, sistem akan mengarahkan Anda ke staf TU. Jangan memasukkan data pribadi.").launch(share=share)
