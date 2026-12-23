"""StatTutor-RAG core: PDF ingestion, hybrid retrieval with re-ranking, and LLM answer generation.

The pipeline mirrors the best configuration found in the notebook:
slide-level chunks -> BM25 + dense (BGE-small, FAISS) -> Reciprocal Rank Fusion -> cross-encoder re-ranking
-> grounded answer from Qwen2.5-Instruct (local) or Google Gemini (API).
"""
from __future__ import annotations

import os
import re
import sys

if sys.platform == "darwin":
    # faiss and torch each bundle their own OpenMP runtime on macOS; two runtimes in one process segfault.
    # One OpenMP thread is plenty for a few hundred slides. Must be set before faiss/torch are imported.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

EMBED_MODEL = os.getenv("STATTUTOR_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: " if "bge" in EMBED_MODEL else ""
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QWEN_MODEL = os.getenv("STATTUTOR_QWEN_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

SYSTEM_PROMPT = (
    "You are StatTutor, a teaching assistant for a university statistics course. "
    "Answer the student's question using ONLY the lecture excerpts provided. Be concise (at most 6 sentences), "
    "use the course notation and include the key formula when relevant. Cite the excerpt IDs you used in square "
    "brackets, e.g. [W11:43]. If the excerpts do not contain the answer, reply exactly: NOT COVERED IN THE LECTURES."
)

_WS = re.compile(r"\s+")
_PAGE_NUM = re.compile(r"^\s*\d+\s*/\s*\d+\s*$")


def _device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _own_weights(module):
    """Copy memory-mapped weights into ordinary (aligned) memory.

    transformers >= 5 can leave CPU weights as views into the memory-mapped safetensors file at unaligned
    addresses; Apple's Accelerate BLAS then returns NaN. Copying them once fixes it (no effect on GPU)."""
    for p in module.parameters():
        if p.device.type == "cpu":
            p.data = p.data.clone()
    return module


@dataclass
class Chunk:
    id: str          # e.g. "W11:43"
    doc: str
    page: int
    title: str
    text: str


def _doc_short_id(path: Path, used: set[str]) -> str:
    """Readable short id from a file name: '..._Week_11.pdf' -> 'W11', '..._Lecture_2.pdf' -> 'L02'."""
    name = path.stem
    m = re.search(r"week[\s_]*(\d+)", name, re.I) or None
    sid = f"W{int(m.group(1)):02d}" if m else None
    if not sid:
        m = re.search(r"lecture[\s_]*(\d+)", name, re.I)
        sid = f"L{int(m.group(1)):02d}" if m else re.sub(r"\W", "", name)[:6].upper()
    base, k = sid, 2
    while sid in used:
        sid, k = f"{base}-{k}", k + 1
    used.add(sid)
    return sid


def load_pdfs(paths: list[str | Path]) -> list[Chunk]:
    """Extract one chunk per slide, removing headers/footers, page numbers and non-content slides."""
    chunks, used = [], set()
    for p in sorted(Path(x) for x in paths):
        doc_id = _doc_short_id(p, used)
        doc = pymupdf.open(p)
        page_lines, titles = [], []
        for page in doc:
            lines = [_WS.sub(" ", l).strip() for l in page.get_text().split("\n")]
            page_lines.append([l for l in lines if l and not _PAGE_NUM.match(l)])
            spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
            max_size = max((s["size"] for s in spans), default=0)
            titles.append(_WS.sub(" ", " ".join(s["text"] for s in spans if s["size"] >= max_size - 0.1)).strip())
        # lines that repeat on > 40% of pages are headers/footers (lecturer name, e-mail, course title)
        freq = Counter(l for lines in page_lines for l in set(lines))
        boiler = {l for l, c in freq.items() if c > 0.4 * len(page_lines) and len(page_lines) > 3}
        texts = [" ".join(l for l in lines if l not in boiler) for lines in page_lines]
        repeated = Counter(texts)
        for i, (text, title) in enumerate(zip(texts, titles), 1):
            if repeated[text] > 1 or len(text.split()) < 15 or text.lower().startswith(("thank you", "table of contents")):
                continue
            chunks.append(Chunk(id=f"{doc_id}:{i}", doc=doc_id, page=i, title=title, text=text))
    return chunks


def _bm25_tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ENGLISH_STOP_WORDS]


@dataclass
class Retriever:
    chunks: list[Chunk]
    embedder: SentenceTransformer = field(repr=False, default=None)
    reranker: CrossEncoder = field(repr=False, default=None)

    def __post_init__(self):
        dev = _device()
        self.embedder = self.embedder or _own_weights(SentenceTransformer(EMBED_MODEL, device=dev))
        self.reranker = self.reranker or CrossEncoder(RERANK_MODEL, device="cpu" if dev == "mps" else dev)
        _own_weights(self.reranker.model)
        self.bm25 = BM25Okapi([_bm25_tokens(c.text) for c in self.chunks])
        emb = self.embedder.encode([c.text for c in self.chunks], batch_size=32, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(np.asarray(emb, dtype="float32"))

    def search(self, query: str, k: int = 4, depth: int = 50, n_rerank: int = 20) -> list[tuple[Chunk, float]]:
        # 1) BM25 and dense candidates, 2) Reciprocal Rank Fusion, 3) cross-encoder re-ranking
        sparse = np.argsort(-self.bm25.get_scores(_bm25_tokens(query)))[:depth]
        q = self.embedder.encode([EMBED_QUERY_PREFIX + query], normalize_embeddings=True)
        _, dense = self.index.search(np.asarray(q, dtype="float32"), min(depth, len(self.chunks)))
        fused = defaultdict(float)
        for ranking in (sparse, dense[0]):
            for r, i in enumerate(ranking):
                fused[int(i)] += 1 / (60 + r + 1)
        cand = sorted(fused, key=fused.get, reverse=True)[:n_rerank]
        scores = self.reranker.predict([(query, self.chunks[i].text) for i in cand])
        order = np.argsort(-scores)[:k]
        return [(self.chunks[cand[i]], float(scores[i])) for i in order]


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    ctx = "\n\n".join(f"[{c.id}] {c.text}" for c, _ in hits)
    return f"Lecture excerpts:\n{ctx}\n\nQuestion: {question}"


class QwenLLM:
    """Local open-source generator (no API key needed)."""

    def __init__(self, name: str = QWEN_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = _device()
        dtype = torch.float16 if self.dev in ("cuda", "mps") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = _own_weights(AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.dev).eval())

    def generate(self, user_prompt: str, history: list[dict] | None = None, max_new_tokens: int = 300) -> str:
        import torch
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + (history or [])[-4:] + [{"role": "user", "content": user_prompt}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(self.dev)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class GeminiLLM:
    """Google Gemini via API. The key is read from the GEMINI_API_KEY environment variable."""

    def __init__(self, model: str = GEMINI_MODEL):
        from google import genai
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("Set the GEMINI_API_KEY environment variable to use the Gemini back-end.")
        self.client, self.model = genai.Client(), model

    def generate(self, user_prompt: str, history: list[dict] | None = None, max_new_tokens: int = 600) -> str:
        from google.genai import types
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
                    for m in (history or [])[-4:]]
        contents.append(types.Content(role="user", parts=[types.Part(text=user_prompt)]))
        resp = self.client.models.generate_content(
            model=self.model, contents=contents,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2, max_output_tokens=max_new_tokens))
        return (resp.text or "").strip()
