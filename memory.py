"""
Persistent memory layer using ChromaDB.
Stores paper embeddings so the agent can retrieve relevant past knowledge
across sessions instead of re-fetching every time.
"""
import chromadb
from chromadb.utils import embedding_functions
from fetcher import Paper
from typing import List
import hashlib

# ── CONFIG ───────────────────────────────────────────────────────────────────
DB_PATH        = "./chroma_store"
COLLECTION_NAME = "research_papers"

# ── SETUP ────────────────────────────────────────────────────────────────────
client = chromadb.PersistentClient(path=DB_PATH)

# Using a free local embedding model (no API cost, runs offline)
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_fn
)

# ── HELPERS ──────────────────────────────────────────────────────────────────
def paper_id(paper: Paper) -> str:
    """Generate a stable unique ID for a paper."""
    return hashlib.md5(paper.arxiv_id.encode()).hexdigest()

def store_papers(papers: List[Paper], query: str):
    """Embed and store papers in ChromaDB, tagged with the query that found them."""
    ids, documents, metadatas = [], [], []

    for paper in papers:
        pid = paper_id(paper)
        # Skip if already stored (avoids duplicate embeddings on re-fetch)
        existing = collection.get(ids=[pid])
        if existing['ids']:
            continue

        ids.append(pid)
        documents.append(f"{paper.title}\n\n{paper.abstract}")
        metadatas.append({
            "title": paper.title,
            "authors": ", ".join(paper.authors[:5]),
            "url": paper.url,
            "published": paper.published,
            "arxiv_id": paper.arxiv_id,
            "source_query": query
        })

    if ids:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print(f"Stored {len(ids)} new papers in memory")
    else:
        print("All papers already in memory (no duplicates added)")

def query_memory(query: str, n_results: int = 5):
    """Search stored papers by semantic similarity to the query."""
    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count())
    )

    if not results['ids'][0]:
        return []

    output = []
    for i in range(len(results['ids'][0])):
        output.append({
            "title": results['metadatas'][0][i]['title'],
            "authors": results['metadatas'][0][i]['authors'],
            "url": results['metadatas'][0][i]['url'],
            "distance": results['distances'][0][i],   # lower = more similar
            "snippet": results['documents'][0][i][:200]
        })
    return output

def memory_stats():
    """Quick stats on what's currently stored."""
    return {"total_papers": collection.count()}


if __name__ == '__main__':
    from fetcher import fetch_arxiv_papers

    # ── Test 1: Fetch and store ──
    query = "retrieval augmented generation"
    print(f"Fetching and storing papers for: '{query}'\n")
    papers = fetch_arxiv_papers(query, max_results=3)
    store_papers(papers, query)

    print(f"\nMemory stats: {memory_stats()}")

    # ── Test 2: Query memory (simulating a NEW session) ──
    print(f"\n--- Simulating a new session querying memory ---")
    results = query_memory("how does RAG reduce hallucination", n_results=3)

    for r in results:
        print(f"\n{r['title']}")
        print(f"  Similarity distance: {r['distance']:.4f}  (lower = more relevant)")
        print(f"  {r['snippet']}...")