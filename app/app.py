"""StatTutor: a Gradio chat app over your lecture PDFs.

Run:  python app/app.py --pdf-dir path/to/lectures        (Qwen runs locally, no key needed)
      GEMINI_API_KEY=... python app/app.py --pdf-dir ...  (enables the Gemini back-end)
"""
from __future__ import annotations

import argparse
import glob
import html
import os
import re
import time

import gradio as gr

GRADIO6 = int(gr.__version__.split(".")[0]) >= 6   # Gradio 6 moved css/theme from Blocks() to launch()

from rag import GeminiLLM, QwenLLM, Retriever, build_prompt, load_pdfs

STATE: dict = {"retriever": None, "llms": {}, "n_docs": 0}
CITE = re.compile(r"\[([A-Z0-9\-]+:\d+)\]")
OOS_THRESHOLD = -5.0   # cross-encoder logit; out-of-course questions score far below this (see notebook §7)


def index_pdfs(paths: list[str]) -> str:
    if not paths:
        return "⚠️ No PDF files given."
    t0 = time.time()
    chunks = load_pdfs(paths)
    STATE["retriever"] = Retriever(chunks)
    STATE["n_docs"] = len({c.doc for c in chunks})
    return f"✅ Indexed **{len(chunks)} slides** from **{STATE['n_docs']} PDF(s)** in {time.time() - t0:.1f}s."


def get_llm(backend: str):
    if backend not in STATE["llms"]:
        STATE["llms"][backend] = GeminiLLM() if backend.startswith("Gemini") else QwenLLM()
    return STATE["llms"][backend]


def sources_html(hits) -> str:
    if not hits:
        return "<i>No sources yet.</i>"
    cards = []
    for c, s in hits:
        cards.append(
            f"<div class='src'><div class='src-h'><b>{html.escape(c.id)}</b> · {html.escape(c.title[:70])}"
            f"<span class='score'>{s:+.2f}</span></div><div class='src-b'>{html.escape(c.text[:420])}…</div></div>")
    return "".join(cards)


def respond(message: str, history: list[dict], backend: str, top_k: int):
    if STATE["retriever"] is None:
        history = history + [{"role": "user", "content": message},
                             {"role": "assistant", "content": "Please upload lecture PDFs and press **Build index** first."}]
        return history, "", sources_html([])
    t0 = time.time()
    hits = STATE["retriever"].search(message, k=int(top_k))
    t_ret = time.time() - t0
    try:
        answer = get_llm(backend).generate(build_prompt(message, hits), history=[m for m in history if isinstance(m.get("content"), str)])
    except Exception as e:  # show configuration problems (e.g. missing API key) in the chat
        answer = f"⚠️ {type(e).__name__}: {e}"
    answer = CITE.sub(lambda m: f"**[{m.group(1)}]**", answer)
    if hits and hits[0][1] < OOS_THRESHOLD:
        answer = "⚠️ *The best matching slide has a very low relevance score, so this topic is probably not covered in the lectures.*\n\n" + answer
    answer += f"\n\n<sub>retrieval {t_ret*1000:.0f} ms · generation {time.time()-t0-t_ret:.1f} s · {backend}</sub>"
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
    return history, "", sources_html(hits)


CSS = """
.src {border:1px solid var(--border-color-primary); border-radius:10px; padding:8px 10px; margin-bottom:8px; font-size:13px}
.src-h {margin-bottom:4px} .score {float:right; font-family:monospace; opacity:.7}
.src-b {opacity:.85; line-height:1.35}
"""

EXAMPLES = [
    "What is overdispersion in Poisson regression and how can it be corrected?",
    "How do I find the stationary point of a second-order response surface?",
    "When should I use the Wilcoxon signed-rank test instead of a t-test?",
    "What is the family-wise error rate for three tests at alpha = 0.05?",
    "Explain the bootstrap method.",
]


def build_ui(default_pdfs: list[str]):
    backends = ["Qwen2.5 (local, free)"] + (["Gemini (API)"] if os.getenv("GEMINI_API_KEY") else [])
    style = {"css": CSS, "theme": gr.themes.Soft()}
    with gr.Blocks(title="StatTutor-RAG", **({} if GRADIO6 else style)) as demo:
        gr.Markdown("# 📊 StatTutor-RAG\nAsk questions about your statistics lectures. Answers are grounded in the slides and cite them.")
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=520, label="Chat", **({} if GRADIO6 else {"type": "messages"}))
                msg = gr.Textbox(placeholder="e.g. How is the odds ratio interpreted in logistic regression?", label="Your question")
                gr.Examples(EXAMPLES, inputs=msg)
            with gr.Column(scale=2):
                with gr.Accordion("Knowledge base", open=STATE["retriever"] is None):
                    files = gr.File(file_count="multiple", file_types=[".pdf"], label="Lecture PDFs")
                    build = gr.Button("Build index", variant="primary")
                    status = gr.Markdown(index_pdfs(default_pdfs) if default_pdfs else "No index yet.")
                backend = gr.Radio(backends, value=backends[-1], label="LLM back-end")
                top_k = gr.Slider(2, 8, value=4, step=1, label="Slides given to the LLM (top-k)")
                gr.Markdown("### Retrieved slides")
                src = gr.HTML(sources_html([]))
        build.click(lambda fs: index_pdfs([f if isinstance(f, str) else f.name for f in (fs or [])]), files, status)
        msg.submit(respond, [msg, chat, backend, top_k], [chat, msg, src])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", default=None, help="folder with lecture PDFs to index at start-up")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    pdfs = sorted(glob.glob(os.path.join(a.pdf_dir, "*.pdf"))) if a.pdf_dir else []
    style = {"css": CSS, "theme": gr.themes.Soft()} if GRADIO6 else {}
    build_ui(pdfs).launch(server_port=a.port, **style)
