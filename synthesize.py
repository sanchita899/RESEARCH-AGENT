"""
Synthesis layer — takes retrieved papers and generates a cited,
structured answer to the user's original question.
"""
from agent import research
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    max_tokens=800
)

def synthesize_answer(question: str, papers: list) -> str:
    """Generate a cited answer using retrieved papers as context."""
    if not papers:
        return "No relevant papers were found to answer this question."

    context = "\n\n".join([
        f"[{i+1}] {p['title']}\n{p['snippet']}\nURL: {p['url']}"
        for i, p in enumerate(papers)
    ])

    prompt = f"""You are a research assistant. Answer the following question using ONLY the provided paper excerpts.
Cite papers using [1], [2] etc. matching the numbers below. If the excerpts don't fully answer the question, say so honestly.

QUESTION: {question}

PAPER EXCERPTS:
{context}

Provide a clear, well-structured answer (3-5 sentences) with inline citations."""

    response = llm.invoke(prompt)
    return response.content


def full_pipeline(question: str):
    """Complete end-to-end: research + synthesize."""
    print(f"Researching: '{question}'\n")
    papers = research(question, verbose=True)

    print(f"\n{'='*60}")
    print("SYNTHESIZED ANSWER")
    print(f"{'='*60}\n")

    answer = synthesize_answer(question, papers)
    print(answer)

    print(f"\n{'='*60}")
    print("SOURCES")
    print(f"{'='*60}")
    for i, p in enumerate(papers, 1):
        print(f"[{i}] {p['title']}")
        print(f"    {p['url']}")

    return answer, papers


if __name__ == '__main__':
    full_pipeline("how does RAG reduce hallucination in LLMs")