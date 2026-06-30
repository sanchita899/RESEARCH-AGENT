"""
Knowledge graph builder — links papers, authors, and concepts using NetworkX.
Enables queries like "what connects topic A to topic B" by traversing the graph.
"""
import networkx as nx
from typing import List, Dict
import re
from collections import Counter

# ── STOPWORDS for basic concept extraction ──────────────────────────────────
STOPWORDS = set("""
the a an and or but in on at to for of with by from is are was were be been
this that these those it its as can may using use used we our paper propose
proposed method approach show shows shown results result based new novel
""".split())

GRAPH_PATH = "./knowledge_graph.gml"

def extract_concepts(text: str, top_n: int = 5) -> List[str]:
    """Extract simple keyword concepts from a paper title/abstract.
    (Lightweight approach — no LLM call needed for this step.)"""
    words = re.findall( r'\b[a-zA-Z]{3,}\b', text.lower())
    words = [w for w in words if w not in STOPWORDS]
    counts = Counter(words)
    return [w for w, _ in counts.most_common(top_n)]


def build_graph(papers: List[Dict]) -> nx.Graph:
    """
    Build a graph connecting:
    - Paper nodes (type='paper')
    - Author nodes (type='author')
    - Concept nodes (type='concept') extracted from title+abstract
    Edges connect papers to their authors and their key concepts.
    """
    G = nx.Graph()

    for paper in papers:
        paper_id = paper.get('arxiv_id', paper['title'][:30])
        G.add_node(paper_id, type='paper', title=paper['title'], url=paper.get('url', ''))

        # Link authors
        authors = paper.get('authors', [])
        if isinstance(authors, str):
            authors = [a.strip() for a in authors.split(',')]
        for author in authors[:5]:
            G.add_node(author, type='author')
            G.add_edge(paper_id, author, relation='authored_by')

        # Link concepts
        text = paper['title'] + ' ' + paper.get('abstract', paper.get('snippet', ''))
        concepts = extract_concepts(text)
        for concept in concepts:
            G.add_node(concept, type='concept')
            G.add_edge(paper_id, concept, relation='discusses')

    return G


def save_graph(G: nx.Graph):
    nx.write_gml(G, GRAPH_PATH)
    print(f"Graph saved: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")


def load_graph() -> nx.Graph:
    try:
        return nx.read_gml(GRAPH_PATH)
    except FileNotFoundError:
        return nx.Graph()


def find_connection(G: nx.Graph, concept_a: str, concept_b: str):
    """
    Find the shortest path between two concepts/papers in the graph.
    This answers: 'how does topic A connect to topic B?'
    """
    concept_a, concept_b = concept_a.lower(), concept_b.lower()

    # Find matching nodes (case-insensitive partial match)
    nodes_a = [n for n in G.nodes if concept_a in str(n).lower()]
    nodes_b = [n for n in G.nodes if concept_b in str(n).lower()]

    if not nodes_a or not nodes_b:
        return None, f"Could not find nodes matching '{concept_a}' or '{concept_b}' in graph"

    for na in nodes_a:
        for nb in nodes_b:
            if nx.has_path(G, na, nb):
                path = nx.shortest_path(G, na, nb)
                return path, None

    return None, "No connection found between these concepts in the current graph"


def graph_summary(G: nx.Graph):
    """Quick stats on graph composition."""
    types = Counter(nx.get_node_attributes(G, 'type').values())
    return dict(types)


if __name__ == '__main__':
    from agent import research

    # Build graph from a research query's results
    print("Researching to build graph...")
    papers = research("retrieval augmented generation hallucination", verbose=False)

    print(f"\nBuilding knowledge graph from {len(papers)} papers...")
    G = build_graph(papers)
    save_graph(G)

    print(f"\nGraph composition: {graph_summary(G)}")

    # Test: find connection between two concepts
    print("\n--- Testing concept connection ---")
    path, error = find_connection(G, "retrieval", "hallucination")
    if path:
        print(f"Connection path: {' → '.join(path)}")
    else:
        print(error)