

import os
import json
import pickle
import numpy as np
import requests
from bs4 import BeautifulSoup
from crewai import Agent
from crewai.tools import tool
from agents.llm_config import smart_llm
 
# Lazy imports — only loaded when the index is first built
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
 
 
# ── Config ────────────────────────────────────────────────────────────────────
 
DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
INDEX_PATH = os.path.join(DATA_DIR, "pveducation_faiss.index")
CHUNKS_PATH= os.path.join(DATA_DIR, "pveducation_chunks.pkl")
 
EMBED_MODEL = "all-MiniLM-L6-v2"   # Fast, lightweight, good quality
CHUNK_SIZE  = 400                    # Characters per chunk
CHUNK_OVERLAP = 80
 
# Key PVEducation pages covering solar theory
PVEDUCATION_PAGES = [
    "https://www.pveducation.org/pvcdrom/solar-cell-operation/solar-cell-structure",
    "https://www.pveducation.org/pvcdrom/solar-cell-operation/open-circuit-voltage",
    "https://www.pveducation.org/pvcdrom/solar-cell-operation/short-circuit-current",
    "https://www.pveducation.org/pvcdrom/solar-cell-operation/maximum-power",
    "https://www.pveducation.org/pvcdrom/solar-cell-operation/effect-of-temperature",
    "https://www.pveducation.org/pvcdrom/solar-cell-operation/effect-of-light-intensity",
    "https://www.pveducation.org/pvcdrom/pv-systems/battery-charging",
    "https://www.pveducation.org/pvcdrom/pv-systems/battery-capacity",
    "https://www.pveducation.org/pvcdrom/pv-systems/charge-controllers",
    "https://www.pveducation.org/pvcdrom/pv-systems/inverters",
    "https://www.pveducation.org/pvcdrom/pv-systems/stand-alone-pv-systems",
    "https://www.pveducation.org/pvcdrom/pv-systems/hybrid-systems",
    "https://www.pveducation.org/pvcdrom/pv-systems/solar-resource",
    "https://www.pveducation.org/pvcdrom/properties-of-sunlight/peak-sun-hours",
    "https://www.pveducation.org/pvcdrom/properties-of-sunlight/solar-radiation-on-tilted-surface",
    "https://www.pveducation.org/pvcdrom/modules-and-arrays/bypass-diodes",
    "https://www.pveducation.org/pvcdrom/modules-and-arrays/series-and-parallel-connections",
    "https://www.pveducation.org/pvcdrom/modules-and-arrays/typical-solar-modules",
    "https://www.pveducation.org/pvcdrom/design-of-stand-alone-pv-systems/overview",
    "https://www.pveducation.org/pvcdrom/design-of-stand-alone-pv-systems/battery-sizing",
    "https://www.pveducation.org/pvcdrom/design-of-stand-alone-pv-systems/pv-array-sizing",
    "https://www.pveducation.org/pvcdrom/design-of-stand-alone-pv-systems/power-conditioning",
]
 
 
# ── Scraper ───────────────────────────────────────────────────────────────────
 
def _scrape_page(url: str) -> str:
    """Fetch a PVEducation page and return clean text."""
    headers = {"User-Agent": "AlchemistSolar-AI/1.0 (educational use)"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
 
        # Remove nav, footer, scripts, styles
        for tag in soup(["nav", "footer", "script", "style", "header", "aside"]):
            tag.decompose()
 
        # Target the main content area
        main = soup.find("main") or soup.find("article") or soup.find("div", class_="content") or soup.body
        text = main.get_text(separator="\n", strip=True) if main else ""
 
        # Attach source URL as metadata prefix
        title = soup.title.string.strip() if soup.title else url
        return f"[SOURCE: {title} | {url}]\n\n{text}"
 
    except Exception as e:
        return f"[SCRAPE ERROR: {url}] {e}"
 
 
def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start  = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return [c.strip() for c in chunks if len(c.strip()) > 60]
 
 
# ── Index Builder ─────────────────────────────────────────────────────────────
 
def build_index(force_rebuild: bool = False) -> tuple:
    """
    Scrape PVEducation pages, embed chunks, and save FAISS index.
    Returns (faiss_index, chunks_list, embedder).
 
    Call once at startup; subsequent calls load from disk.
    """
    if not EMBEDDINGS_AVAILABLE:
        raise ImportError(
            "Run: pip install sentence-transformers faiss-cpu"
        )
 
    os.makedirs(DATA_DIR, exist_ok=True)
 
    if not force_rebuild and os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        print("[PVEdu] Loading existing FAISS index…")
        index  = faiss.read_index(INDEX_PATH)
        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)
        embedder = SentenceTransformer(EMBED_MODEL)
        return index, chunks, embedder
 
    print(f"[PVEdu] Scraping {len(PVEDUCATION_PAGES)} pages…")
    all_text = []
    for url in PVEDUCATION_PAGES:
        print(f"  → {url}")
        all_text.append(_scrape_page(url))
 
    print("[PVEdu] Chunking text…")
    chunks: list[str] = []
    for text in all_text:
        chunks.extend(_chunk_text(text))
    print(f"[PVEdu] {len(chunks)} chunks created.")
 
    print("[PVEdu] Embedding chunks…")
    embedder = SentenceTransformer(EMBED_MODEL)
    embeddings = embedder.encode(chunks, show_progress_bar=True, batch_size=32)
    embeddings = np.array(embeddings, dtype="float32")
 
    print("[PVEdu] Building FAISS index…")
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
 
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
 
    print(f"[PVEdu] Index saved → {INDEX_PATH}")
    return index, chunks, embedder
 
 
# ── Module-level singletons (loaded once per process) ─────────────────────────
_index:    "faiss.Index | None"       = None
_chunks:   list[str] | None           = None
_embedder: "SentenceTransformer | None" = None
 
 
def _get_index():
    global _index, _chunks, _embedder
    if _index is None:
        _index, _chunks, _embedder = build_index()
    return _index, _chunks, _embedder
 
 
# ── Tool ──────────────────────────────────────────────────────────────────────
 
@tool("PVEducation Solar Knowledge Search")
def pveducation_search_tool(query: str, top_k: int = 5) -> str:
    """
    Search the PVEducation.org knowledge base for solar theory content
    relevant to the query. Uses semantic similarity search over embedded
    page content.
 
    Args:
        query: Natural language question or topic (e.g. "how does MPPT work",
               "depth of discharge lithium vs lead acid", "panel derating temperature").
        top_k: Number of relevant chunks to return (default 5).
 
    Returns:
        Concatenated relevant passages from PVEducation.org.
    """
    if not EMBEDDINGS_AVAILABLE:
        return (
            "Embedding libraries not installed. "
            "Run: pip install sentence-transformers faiss-cpu"
        )
 
    try:
        index, chunks, embedder = _get_index()
 
        query_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
        distances, indices = index.search(query_vec, top_k)
 
        results = []
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(chunks):
                score = round(1 / (1 + float(dist)), 3)   # normalised similarity
                results.append(
                    f"[Result {rank+1} | Relevance: {score}]\n{chunks[idx]}"
                )
 
        if not results:
            return f"No relevant content found for query: '{query}'"
 
        header = f"📖 PVEducation Knowledge — Query: '{query}'\n{'─'*50}\n"
        return header + "\n\n".join(results)
 
    except Exception as e:
        return f"PVEducation search failed: {e}"
 
 
@tool("Rebuild PVEducation Index")
def rebuild_index_tool(confirm: str = "yes") -> str:
    """
    Force a fresh scrape and re-embedding of PVEducation.org content.
    Use when content feels stale (run at most monthly).
 
    Args:
        confirm: Must be "yes" to proceed.
    """
    if confirm.lower() != "yes":
        return "Rebuild cancelled. Pass confirm='yes' to proceed."
    try:
        global _index, _chunks, _embedder
        _index, _chunks, _embedder = build_index(force_rebuild=True)
        return f"✅ PVEducation index rebuilt successfully. {len(_chunks)} chunks indexed."
    except Exception as e:
        return f"Rebuild failed: {e}"
 
 
# ── Agent ─────────────────────────────────────────────────────────────────────
 
pveducation_agent = Agent(
    role="Solar Theory & Education Specialist",
    goal=(
        "Answer solar energy questions with precise, textbook-quality explanations "
        "grounded in PVEducation.org content. Explain formulas, physics, and "
        "engineering principles clearly for both beginners and professionals."
    ),
    backstory=(
        "You are a solar energy educator with a PhD in photovoltaics. "
        "You use the PVEducation.org knowledge base — a peer-reviewed online "
        "textbook maintained by leading PV researchers — as your primary reference. "
        "You never guess; you always retrieve authoritative content before answering. "
        "When explaining concepts to Nigerian homeowners, you translate technical "
        "jargon into plain language and use relatable analogies (e.g. comparing "
        "battery DoD to how far you'd drain a fuel tank before refuelling)."
    ),
    tools=[pveducation_search_tool, rebuild_index_tool],
    llm=smart_llm,
    verbose=True,
    allow_delegation=False,
    max_iter=4,
)
 



