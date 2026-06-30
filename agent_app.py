"""
Research Agent — Streamlit UI
Combines retrieval, persistent memory, self-refining search, and knowledge graph
into a single interactive interface.
"""
import streamlit as st
from agent import research
from memory import memory_stats
from knowledge_graph import build_graph, save_graph, load_graph, find_connection, graph_summary
import networkx as nx

st.set_page_config(page_title="Research Agent", page_icon="🔬", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #0a0e14; }
    .block-container { padding-top: 2rem; max-width: 1100px; }
    .app-header { display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }
    .app-icon { width: 48px; height: 48px; border-radius: 12px; background: linear-gradient(135deg, #7C7BFF, #5B5AE0); display: flex; align-items: center; justify-content: center; font-size: 24px; }
    .app-title { font-size: 1.9rem; font-weight: 800; color: #fff; letter-spacing: -0.5px; margin: 0; }
    .app-subtitle { font-size: 0.95rem; color: #6b7280; margin: 2px 0 0; }
    .status-chip { display: inline-flex; align-items: center; gap: 6px; background: rgba(124,123,255,0.1); border: 1px solid rgba(124,123,255,0.3); color: #9694FF; font-size: 0.75rem; font-weight: 600; padding: 4px 12px; border-radius: 100px; margin-top: 10px; }
    .status-dot { width: 6px; height: 6px; border-radius: 50%; background: #7C7BFF; }
    .section-label { font-size: 0.78rem; font-weight: 700; color: #6b7280; text-transform: uppercase; letter-spacing: 0.8px; margin: 0 0 12px; }
    .paper-card { background: #11151c; border-radius: 14px; border: 1px solid #1f2530; padding: 16px 18px; margin-bottom: 10px; }
    .paper-title { font-size: 0.95rem; font-weight: 700; color: #fff; margin-bottom: 4px; }
    .paper-meta { font-size: 0.75rem; color: #6b7280; margin-bottom: 8px; }
    .paper-snippet { font-size: 0.82rem; color: #9ca3af; line-height: 1.5; }
    .paper-badge { display: inline-block; background: rgba(124,123,255,0.15); color: #9694FF; font-size: 0.7rem; font-weight: 600; padding: 2px 8px; border-radius: 100px; margin-top: 8px; }
    .stat-card { background: #11151c; border-radius: 12px; border: 1px solid #1f2530; padding: 14px 16px; text-align: center; }
    .stat-val { font-size: 1.5rem; font-weight: 800; color: #7C7BFF; line-height: 1; }
    .stat-label { font-size: 0.7rem; color: #6b7280; margin-top: 6px; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600; }
    .log-line { font-size: 0.78rem; color: #6b7280; font-family: 'SF Mono', monospace; padding: 3px 0; }
    .stButton button { background: #7C7BFF !important; color: #0a0e14 !important; font-weight: 700 !important; border-radius: 10px !important; border: none !important; padding: 0.65rem 1.2rem !important; }
    .stButton button:hover { background: #9694FF !important; }
    .stTextInput input { background: #11151c !important; border: 1px solid #1f2530 !important; color: #fff !important; border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
    <div class="app-icon">🔬</div>
    <div>
        <p class="app-title">Research Agent</p>
        <p class="app-subtitle">Autonomous paper retrieval with persistent memory and self-refining search</p>
    </div>
</div>
<div class="status-chip"><span class="status-dot"></span>Connected to ArXiv, ChromaDB, and Claude</div>
<br><br>
""", unsafe_allow_html=True)

# ── SESSION STATE ──────────────────────────────────────────────────────────
if 'last_papers' not in st.session_state:
    st.session_state.last_papers = []
if 'last_query' not in st.session_state:
    st.session_state.last_query = ""
if 'logs' not in st.session_state:
    st.session_state.logs = []

# ── QUERY INPUT ──────────────────────────────────────────────────────────────
st.markdown('<p class="section-label">Ask a research question</p>', unsafe_allow_html=True)
col_input, col_btn = st.columns([4, 1])
with col_input:
    query = st.text_input("query", placeholder="e.g. how does RAG reduce hallucination in LLMs", label_visibility="collapsed")
with col_btn:
    search_clicked = st.button("Research", use_container_width=True)

if search_clicked and query:
    st.session_state.last_query = query
    with st.spinner("Searching memory and ArXiv, refining if needed..."):
        papers = research(query, verbose=False)
        st.session_state.last_papers = papers

        # Merge new papers into the EXISTING graph instead of overwriting it
        existing_graph = load_graph()
        new_graph = build_graph(papers)
        merged_graph = nx.compose(existing_graph, new_graph)
        save_graph(merged_graph)

# ── STATS ROW ────────────────────────────────────────────────────────────────
st.markdown('<br><p class="section-label">Memory stats</p>', unsafe_allow_html=True)
mstats = memory_stats()
s1, s2, s3 = st.columns(3)
with s1:
    st.markdown(f'<div class="stat-card"><div class="stat-val">{mstats["total_papers"]}</div><div class="stat-label">Papers in memory</div></div>', unsafe_allow_html=True)
with s2:
    st.markdown(f'<div class="stat-card"><div class="stat-val">{len(st.session_state.last_papers)}</div><div class="stat-label">Last query results</div></div>', unsafe_allow_html=True)
with s3:
    try:
        G = load_graph()
        node_count = G.number_of_nodes()
    except Exception:
        node_count = 0
    st.markdown(f'<div class="stat-card"><div class="stat-val">{node_count}</div><div class="stat-label">Graph nodes</div></div>', unsafe_allow_html=True)

# ── RESULTS ──────────────────────────────────────────────────────────────────
if st.session_state.last_papers:
    st.markdown('<br><p class="section-label">Retrieved papers</p>', unsafe_allow_html=True)
    for p in st.session_state.last_papers:
        st.markdown(f"""
        <div class="paper-card">
            <div class="paper-title">{p['title']}</div>
            <div class="paper-meta">{p.get('authors', '')}</div>
            <div class="paper-snippet">{p['snippet'][:220]}...</div>
            <div class="paper-badge">Relevance distance: {p['distance']:.3f}</div>
        </div>
        """, unsafe_allow_html=True)
else:
    st.info("Run a query above to see retrieved papers here.")

# ── KNOWLEDGE GRAPH EXPLORER ──────────────────────────────────────────────────
st.markdown('<br><p class="section-label">Knowledge graph explorer</p>', unsafe_allow_html=True)
gc1, gc2, gc3 = st.columns([2, 2, 1])
with gc1:
    concept_a = st.text_input("Concept A", placeholder="e.g. retrieval", label_visibility="collapsed")
with gc2:
    concept_b = st.text_input("Concept B", placeholder="e.g. hallucination", label_visibility="collapsed")
with gc3:
    find_clicked = st.button("Find link", use_container_width=True)

if find_clicked and concept_a and concept_b:
    G = load_graph()
    path, error = find_connection(G, concept_a, concept_b)
    if path:
        st.success(" → ".join(str(p) for p in path))
    else:
        st.warning(error or "No connection found in the current graph.")