# Research Agent — Autonomous Paper Retrieval with Persistent Memory

An autonomous research agent that fetches, synthesizes, and remembers academic papers in response to natural language queries — going beyond naive RAG through a self-refining retrieval loop and a persistent knowledge graph.

## Why this exists

Most "AI research assistant" demos are a single retrieval pass wrapped around an LLM call. This project asks a different question: what happens when the agent evaluates its own retrieval quality, and tries again if it isn't good enough — and what happens when it remembers what it found, across sessions, instead of starting from zero every time?

## How it works

1. **Retrieval** — given a query, the agent first checks its own persistent memory (ChromaDB) for relevant papers before hitting any external API.
2. **Relevance scoring** — retrieved candidates are scored by embedding cosine distance against the query. Anything below a relevance threshold is discarded.
3. **Self-refining loop** — if too few relevant papers are found, the agent fetches fresh results from ArXiv, and if *still* not enough, asks an LLM to rewrite the search query into something more specific, then retries — up to 3 attempts.
4. **Knowledge graph** — every retrieved paper is decomposed into paper, author, and concept nodes and merged into a persistent NetworkX graph, enabling queries like "what connects concept A to concept B."
5. **Synthesis** — once enough relevant papers are found, an LLM generates a structured, cited answer using only the retrieved excerpts as grounding context.

## Architecture

```
Query
  -> Check ChromaDB memory (semantic search via sentence-transformers)
  -> Relevant enough? --No--> Fetch from ArXiv -> Store in memory -> Re-check
                                      |
                              Still not enough?
                                      |
                            Refine query via LLM -> retry (max 3x)
  -> Yes
  -> Build/merge knowledge graph (papers, authors, concepts)
  -> Synthesize cited answer via LLM (Claude)
```

## Tech stack

`Python` `LangChain` `Anthropic Claude API` `ChromaDB` `sentence-transformers` `NetworkX` `ArXiv API` `Streamlit`

## Project structure

```
research-agent/
  fetcher.py           ArXiv paper fetching, returns structured Paper objects
  memory.py             ChromaDB persistent vector store, embedding + semantic search
  agent.py               Core self-refining retrieval loop
  knowledge_graph.py     Builds and queries the paper/author/concept graph
  synthesize.py          LLM-powered cited answer generation
  agent_app.py            Streamlit web interface
  chroma_store/           Persisted vector database (created on first run)
```

## Running locally

```bash
git clone https://github.com/<your-username>/research-agent.git
cd research-agent
python3 -m venv agent_env
source agent_env/bin/activate

pip install -r requirements.txt

echo "ANTHROPIC_API_KEY=your_key_here" > .env

streamlit run agent_app.py
```

## Design decisions

**Why a self-refining loop instead of single-pass RAG?** Naive RAG retrieves once and hopes the results are good. In practice, a single ArXiv query often returns tangentially related papers. By scoring relevance and re-querying with a refined search term when results are weak, the agent actively improves its own retrieval instead of passing low-quality context to the LLM.

**Why ChromaDB for memory instead of just stuffing context into the prompt?** In-context memory is limited by the context window and resets every session. Persistent vector storage means the agent retains everything it has ever retrieved, and new queries benefit from prior research without re-fetching identical papers from ArXiv.

**Why local sentence-transformer embeddings instead of an API-based embedding model?** Keeps the retrieval and memory layers fully functional and free to run, independent of LLM API credits — only the final synthesis step requires a paid API call.

**Why NetworkX instead of Neo4j?** For a project at this scale, an in-memory/file-persisted graph is simpler to set up, requires no separate database server, and is trivially portable. Neo4j would be the right choice at much larger scale with more complex graph queries.

## Limitations and honest notes

- Concept extraction in the knowledge graph currently uses keyword frequency, not semantic extraction. Two genuinely related concepts won't connect in the graph unless they literally co-occur in a shared paper's title/abstract. With more papers in memory, the graph becomes denser and connections more reliable.
- The self-refining loop currently caps at 3 attempts to bound latency and API cost. For genuinely obscure topics, ArXiv may simply not have strong source material, and no amount of query refinement will fix that.
- Synthesis is grounded only in retrieved abstracts, not full paper text. This keeps the pipeline fast but means nuanced claims buried deep in a paper's methodology may be missed.

## Author

Sanchita Yadav — B.Tech, Artificial Intelligence and Machine Learning, IGDTUW
