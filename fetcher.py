"""
Paper fetcher — pulls papers from ArXiv based on a query.
This is step 1 of the Research Agent pipeline.
"""
import arxiv
from dataclasses import dataclass
from typing import List

@dataclass
class Paper:
    title: str
    authors: List[str]
    abstract: str
    url: str
    published: str
    arxiv_id: str

def fetch_arxiv_papers(query: str, max_results: int = 5) -> List[Paper]:
    """Fetch papers from ArXiv matching the query."""
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []
    client = arxiv.Client()
    for result in client.results(search):
        papers.append(Paper(
            title=result.title.strip(),
            authors=[a.name for a in result.authors],
            abstract=result.summary.strip().replace('\n', ' '),
            url=result.entry_id,
            published=str(result.published.date()),
            arxiv_id=result.entry_id.split('/')[-1]
        ))
    return papers


if __name__ == '__main__':
    # Quick test
    query = "retrieval augmented generation"
    print(f"Searching ArXiv for: '{query}'\n")
    
    papers = fetch_arxiv_papers(query, max_results=3)
    
    for i, p in enumerate(papers, 1):
        print(f"{i}. {p.title}")
        print(f"   Authors: {', '.join(p.authors[:3])}{'...' if len(p.authors) > 3 else ''}")
        print(f"   Published: {p.published}")
        print(f"   ArXiv ID: {p.arxiv_id}")
        print(f"   Abstract: {p.abstract[:200]}...")
        print()