"""
Core Research Agent — combines fetching, memory, and self-refining retrieval.
This is the main differentiator: if retrieved papers aren't relevant enough,
the agent refines its search query and tries again.
"""
from fetcher import fetch_arxiv_papers
from memory import store_papers, query_memory, memory_stats
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
import os

load_dotenv()

# ── CONFIG ───────────────────────────────────────────────────────────────────
RELEVANCE_THRESHOLD = 0.75   # distance below this = relevant (lower is better)
MIN_RELEVANT_PAPERS = 2      # need at least this many good papers
MAX_REFINE_ATTEMPTS = 3

llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    max_tokens=300
)

# ── HELPERS ──────────────────────────────────────────────────────────────────
def refine_query(original_query: str, attempt: int) -> str:
    """Use the LLM to generate a better search query when results are poor."""
    prompt = f"""The following ArXiv search query did not return highly relevant results: "{original_query}"

Generate ONE improved, more specific search query that would find better academic papers on this topic.
Return ONLY the refined query text, nothing else. No quotes, no explanation."""

    response = llm.invoke(prompt)
    refined = response.content.strip().strip('"')
    return refined

def get_relevant_papers(query: str, n_results: int = 5):
    """Query memory and filter to only relevant results."""
    results = query_memory(query, n_results=n_results)
    relevant = [r for r in results if r['distance'] <= RELEVANCE_THRESHOLD]
    return results, relevant

# ── SELF-REFINING RETRIEVAL LOOP ─────────────────────────────────────────────
def research(query: str, verbose: bool = True):
    """
    Main agent loop:
    1. Check memory first (might already know enough)
    2. If not enough relevant results, fetch new papers from ArXiv
    3. Score relevance — if still not good enough, refine the query and retry
    4. Stop after MAX_REFINE_ATTEMPTS or when enough relevant papers are found
    """
    current_query = query
    all_relevant = []

    for attempt in range(1, MAX_REFINE_ATTEMPTS + 1):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Attempt {attempt} — Query: '{current_query}'")
            print(f"{'='*60}")

        # Step 1: check what's already in memory
        all_results, relevant = get_relevant_papers(current_query)

        if verbose:
            print(f"Found {len(all_results)} candidates in memory, {len(relevant)} relevant (distance <= {RELEVANCE_THRESHOLD})")

        # Step 2: if not enough relevant, fetch fresh papers from ArXiv
        if len(relevant) < MIN_RELEVANT_PAPERS:
            if verbose:
                print(f"Not enough relevant papers — fetching fresh from ArXiv...")
            new_papers = fetch_arxiv_papers(current_query, max_results=5)
            store_papers(new_papers, current_query)

            # Re-check memory after fetching
            all_results, relevant = get_relevant_papers(current_query)
            if verbose:
                print(f"After fetching: {len(relevant)} relevant papers")

        all_relevant.extend(relevant)

        # Step 3: do we have enough now?
        unique_relevant = {r['title']: r for r in all_relevant}.values()
        if len(unique_relevant) >= MIN_RELEVANT_PAPERS:
            if verbose:
                print(f"\n✓ Found {len(unique_relevant)} relevant papers — stopping here")
            return list(unique_relevant)

        # Step 4: refine the query for next attempt
        if attempt < MAX_REFINE_ATTEMPTS:
            if verbose:
                print(f"Still not enough — refining query...")
            current_query = refine_query(current_query, attempt)

    if verbose:
        print(f"\nReached max attempts. Returning best {len(all_relevant)} results found.")
    unique_relevant = list({r['title']: r for r in all_relevant}.values())
    return unique_relevant


if __name__ == '__main__':
    results = research("how does RAG reduce hallucination in LLMs")

    print(f"\n\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    for r in results:
        print(f"\n• {r['title']}")
        print(f"  Relevance distance: {r['distance']:.4f}")
        print(f"  {r['snippet'][:150]}...")