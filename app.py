
"""
ClaimTrace — Evidence-Driven Claim Verification
Editorial-style Streamlit interface.

Run locally:
    python -m streamlit run app.py
"""

import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.pipeline import get_pipeline
from src.verification import LABEL_SUPPORTED, LABEL_REFUTED, LABEL_NEI

st.set_page_config(
    page_title="ClaimTrace | Evidence-driven verification",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual system ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

    :root {
        --paper: #F7F8FA;
        --surface: #FFFFFF;
        --ink: #1F2937;
        --muted: #667085;
        --line: #E5E7EB;
        --olive: #596447;
        --olive-light: #EDF0E7;
        --red: #A4483F;
        --red-light: #F8ECE9;
        --amber: #946C26;
        --amber-light: #F7F0DF;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background: var(--paper);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(247, 248, 250, 0.96);
    }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
        color: var(--ink);
    }

    [data-testid="stSidebar"] > div {
        padding-top: 1.4rem;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #374151;
    }

    .block-container {
        max-width: 1240px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3, h4 {
        color: var(--ink);
    }

    .brand-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 1.7rem;
    }

    .brand-mark {
        width: 42px;
        height: 42px;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid #D5D9CE;
        border-radius: 50%;
        color: var(--olive);
        font-size: 20px;
        background: var(--surface);
        flex-shrink: 0;
    }

    .brand-name {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -.04em;
        color: var(--ink);
        line-height: 1.1;
    }

    .brand-kicker {
        font-family: 'DM Mono', monospace;
        text-transform: uppercase;
        letter-spacing: .14em;
        font-size: .65rem;
        color: var(--muted);
        margin-top: 4px;
    }

    .eyebrow {
        font-family: 'DM Mono', monospace;
        font-size: .72rem;
        letter-spacing: .14em;
        text-transform: uppercase;
        color: var(--olive);
        margin-bottom: .75rem;
    }

    .hero-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: clamp(2.4rem, 5vw, 4.3rem);
        line-height: 1.04;
        letter-spacing: -.045em;
        max-width: 850px;
        margin: 0 0 1rem 0;
        color: var(--ink);
    }

    .hero-copy {
        font-size: 1.05rem;
        line-height: 1.7;
        max-width: 720px;
        color: #596273;
        margin-bottom: 1.5rem;
    }

    .section-heading {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.7rem;
        letter-spacing: -.025em;
        margin: .2rem 0 .3rem 0;
        color: var(--ink);
    }

    .section-note {
        color: var(--muted);
        font-size: .92rem;
        line-height: 1.6;
        margin-bottom: 1.2rem;
    }

    .eyebrow-rule {
        border: 0;
        border-top: 1px solid var(--line);
        margin: 1.8rem 0;
    }

    .small-label {
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: .1em;
        font-family: 'DM Mono', monospace;
        font-size: .66rem;
        line-height: 1.6;
    }

    .verdict {
        padding: 1.25rem 1.4rem;
        border-radius: 12px;
        border: 1px solid var(--line);
        background: var(--surface);
        margin: .8rem 0 1.2rem 0;
        box-shadow: 0 2px 8px rgba(31, 41, 55, 0.035);
    }

    .verdict-supported { border-left: 5px solid var(--olive); }
    .verdict-refuted { border-left: 5px solid var(--red); }
    .verdict-nei { border-left: 5px solid var(--amber); }

    .verdict-label {
        font-family: 'DM Mono', monospace;
        text-transform: uppercase;
        letter-spacing: .1em;
        font-size: .68rem;
        color: var(--muted);
    }

    .verdict-value {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.9rem;
        font-weight: 600;
        line-height: 1.25;
        margin-top: .25rem;
        color: var(--ink);
    }

    .verdict-description {
        color: var(--muted);
        line-height: 1.6;
        margin-top: .35rem;
    }

    .evidence-shell {
        border: 1px solid var(--line);
        background: var(--surface);
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin: .65rem 0;
        transition: border-color .18s ease, box-shadow .18s ease;
    }

    .evidence-shell:hover {
        border-color: #C9CEC4;
        box-shadow: 0 3px 10px rgba(31, 41, 55, 0.045);
    }

    .evidence-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: .75rem;
        flex-wrap: wrap;
        margin-bottom: .8rem;
    }

    .score-pill {
        display: inline-block;
        background: var(--olive-light);
        color: var(--olive);
        border: 1px solid #DDE3D5;
        padding: .25rem .65rem;
        border-radius: 999px;
        font-family: 'DM Mono', monospace;
        font-size: .72rem;
        font-weight: 600;
        white-space: nowrap;
    }

    .evidence-source {
        font-family: 'DM Mono', monospace;
        font-size: .72rem;
        line-height: 1.6;
        color: var(--olive);
        overflow-wrap: anywhere;
    }

    .evidence-quote {
        font-size: .97rem;
        line-height: 1.75;
        color: var(--ink);
        overflow-wrap: anywhere;
    }

    .footer-note {
        border-top: 1px solid var(--line);
        padding-top: 1rem;
        margin-top: 2rem;
        color: var(--muted);
        font-family: 'DM Mono', monospace;
        font-size: .68rem;
        letter-spacing: .04em;
        line-height: 1.7;
    }

    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        padding: 1rem 1.1rem;
        border-radius: 12px;
        box-shadow: 0 2px 7px rgba(31, 41, 55, 0.025);
    }

    div[data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: .85rem;
    }

    div[data-testid="stMetricValue"] {
        color: var(--ink);
        font-weight: 650;
    }

    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background: var(--olive);
        color: #FFFFFF;
        border: 1px solid var(--olive);
        border-radius: 9px;
        padding: .7rem 1.15rem;
        font-weight: 600;
        transition: background .18s ease, box-shadow .18s ease, transform .18s ease;
    }

    div.stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
        background: #424C34;
        border-color: #424C34;
        box-shadow: 0 3px 8px rgba(66, 76, 52, .16);
    }

    div.stButton > button[kind="primary"]:active,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"]:active {
        transform: translateY(1px);
    }

    div.stButton > button {
        border-radius: 9px;
        border-color: var(--line);
        color: var(--ink);
        transition: border-color .18s ease, background .18s ease;
    }

    div.stButton > button:hover {
        border-color: #AEB6A5;
        background: #F7F8F5;
    }

    div[data-testid="stTabs"] button {
        font-weight: 600;
    }

    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--olive);
    }

    textarea, input {
        border-radius: 10px !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 10px;
        overflow: hidden;
    }

    .stCaption, [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

/* ---------- Tables and dataframes ---------- */
div[data-testid="stDataFrame"],
div[data-testid="stTable"] {
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow: hidden;
}

div[data-testid="stDataFrame"] [role="columnheader"] {
    background: #F1F3EE;
    color: #374151;
    font-weight: 600;
}

div[data-testid="stDataFrame"] [role="gridcell"] {
    color: var(--ink);
    font-size: 0.9rem;
}

/* ---------- Tabs ---------- */
div[data-testid="stTabs"] [role="tablist"] {
    gap: 0.45rem;
    border-bottom: 1px solid var(--line);
}

div[data-testid="stTabs"] button[role="tab"] {
    color: var(--muted);
    font-weight: 600;
    padding: 0.7rem 1rem;
    border-radius: 8px 8px 0 0;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--olive);
    border-bottom: 3px solid var(--olive);
}

/* ---------- Inputs ---------- */
div[data-testid="stTextArea"] textarea,
div[data-testid="stTextInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background: #FFFFFF;
    border-radius: 9px;
}

div[data-testid="stTextArea"] textarea:focus,
div[data-testid="stTextInput"] input:focus {
    border-color: var(--olive);
    box-shadow: 0 0 0 1px var(--olive);
}

/* ---------- Dividers and supporting text ---------- */
hr {
    border-color: var(--line);
}

.stCaption,
[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

/* ---------- Responsive spacing ---------- */
@media (max-width: 700px) {
    .block-container {
        padding: 1rem 0.85rem 2.5rem 0.85rem;
    }

    .section-heading {
        font-size: 1.45rem;
    }

    .evidence-shell {
        padding: 0.85rem;
    }
}

/* ---------- Consistent section spacing ---------- */
.section-heading {
    color: var(--ink);
    line-height: 1.3;
    margin-top: 0.35rem;
    margin-bottom: 0.45rem;
}

.section-note {
    color: var(--muted);
    line-height: 1.65;
    margin-bottom: 1.15rem;
}

.eyebrow-rule {
    margin: 2rem 0;
    border-top: 1px solid var(--line);
}

/* ---------- Professional footer ---------- */
.footer-note {
    margin-top: 3rem;
    padding: 1.2rem 0 0.5rem;
    border-top: 1px solid var(--line);
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    line-height: 1.8;
    letter-spacing: 0.035em;
}

/* ---------- Form spacing ---------- */
div[data-testid="stForm"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 1.25rem;
    box-shadow: 0 2px 8px rgba(31, 41, 55, 0.025);
}

/* ---------- Consistent interactive states ---------- */
button:focus-visible,
input:focus-visible,
textarea:focus-visible {
    outline: 2px solid var(--olive);
    outline-offset: 2px;
}


    
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_cached_pipeline():
    """Initialize and cache the ClaimTrace pipeline."""
    return get_pipeline()


pipeline = load_cached_pipeline()

ARTIFACTS = ROOT / "artifacts"
METRICS_PATH = ARTIFACTS / "metrics_summary.json"
EVAL_CSV_PATH = ARTIFACTS / "eval_results.csv"

SAMPLE_CLAIMS = [
    "— Choose a sample claim —",
    "Nikolaj Coster-Waldau played Jaime Lannister in Game of Thrones.",
    "Michael Bay has never directed any action film.",
    "The Godfather was directed by Francis Ford Coppola.",
    "Murda Beatz produced the hit single Nice for What by Drake.",
    "Mount Everest has an elevation lower than 5000 metres.",
    "Marie Curie spoke fluent Esperanto with her students.",
    "Roman Atwood owns an antique bicycle collection in Kyoto.",
]

VERDICT_DETAILS = {
    LABEL_SUPPORTED: (
        "Supported",
        "The retrieved evidence is predicted to support this claim.",
    ),
    LABEL_REFUTED: (
        "Refuted",
        "The retrieved evidence is predicted to contradict this claim.",
    ),
    LABEL_NEI: (
        "Not enough information",
        "The available evidence was not sufficient to support or refute this claim.",
    ),
}


def load_metrics():
    try:
        if METRICS_PATH.exists():
            with METRICS_PATH.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
                return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
    return {}


def normalize_method_metrics(methods_data):
    """Normalize saved metrics whether methods is a list or dictionary."""
    if isinstance(methods_data, dict):
        return {
            str(name).lower(): values
            for name, values in methods_data.items()
            if isinstance(values, dict)
        }

    if isinstance(methods_data, list):
        normalized = {}
        for index, item in enumerate(methods_data):
            if not isinstance(item, dict):
                continue

            name = (
                item.get("method")
                or item.get("retrieval_method")
                or item.get("name")
                or f"method_{index + 1}"
            )
            normalized[str(name).lower()] = item

        return normalized

    return {}


def safe_number(value, digits=4):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">⌕</div>
          <div>
            <div class="brand-name">ClaimTrace</div>
            <div class="brand-kicker">Evidence workspace</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="eyebrow">Configuration</div>',
        unsafe_allow_html=True,
    )

    retrieval_method = st.selectbox(
        "Evidence retrieval",
        options=["hybrid", "bm25", "semantic"],
        format_func=lambda value: {
            "hybrid": "Hybrid · BM25 + Semantic",
            "bm25": "BM25 · Keyword matching",
            "semantic": "Semantic · Meaning similarity",
        }[value],
        index=0,
        help="Choose how ClaimTrace searches its evidence corpus.",
    )

    top_k = st.slider(
        "Evidence sentences to retrieve",
        min_value=1,
        max_value=10,
        value=5,
    )

    use_baseline = st.toggle(
        "Use baseline classifier",
        value=False,
        help="Compare the feature baseline with the neural NLI verifier.",
    )

    st.markdown("---")
    st.markdown(
        '<div class="eyebrow">Corpus snapshot</div>',
        unsafe_allow_html=True,
    )
    st.metric("Indexed sentences", len(pipeline.sentences))
    st.caption("Current corpus: a small sample built from 7 Wikipedia articles.")
    st.caption("Results depend on the evidence available in this corpus.")

    metrics = load_metrics()
    methods = normalize_method_metrics(metrics.get("methods", {}))
    current_metrics = methods.get(retrieval_method.lower(), {})

    if current_metrics:
        st.markdown("---")
        st.markdown(
            '<div class="eyebrow">Saved benchmark</div>',
            unsafe_allow_html=True,
        )
        try:
            accuracy = float(current_metrics.get("accuracy", 0) or 0)
            accuracy_text = f"{accuracy:.1%}"
        except (TypeError, ValueError):
            accuracy_text = "—"

        st.metric("Sample accuracy", accuracy_text)
        st.metric("Macro F1", safe_number(current_metrics.get("macro_f1")))
        st.caption(
            f"Evaluation sample: "
            f"{metrics.get('metadata', {}).get('eval_file', 'Not recorded')} · "
            f"{current_metrics.get('sample_size', '—')} claims"
        )

    st.markdown("---")
    st.caption("AI & Data Science · Research prototype")
    
# ---------- Header and claim form ----------
st.markdown(
    '<div class="eyebrow">Research tool / Claim verification</div>'
    '<div class="hero-title">Follow the evidence.<br>Question the claim.</div>'
    '<div class="hero-copy">ClaimTrace retrieves relevant sentences and uses natural language inference '
    'to estimate whether a factual statement is supported, refuted, or still uncertain.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-heading">Examine a claim</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="section-note">Enter a statement, or load a sample claim to explore the workflow.</div>',
    unsafe_allow_html=True,
)

with st.form("claim_verification_form", clear_on_submit=False):
    selected_sample = st.selectbox("Sample claims", options=SAMPLE_CLAIMS, index=0)

    claim_text = st.text_area(
        "Claim to verify",
        value="" if selected_sample == SAMPLE_CLAIMS[0] else selected_sample,
        height=120,
        placeholder="For example: The Eiffel Tower is located in Paris, France.",
        help="Enter one factual statement at a time.",
    )

    submitted = st.form_submit_button(
        "Verify claim  →",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not claim_text.strip():
        st.warning("Please enter a claim before starting verification.")
    else:
        with st.spinner("Searching the evidence corpus and checking the claim…"):
            try:
                result = pipeline.verify_claim(
                    claim=claim_text.strip(),
                    retrieval_method=retrieval_method,
                    top_k=top_k,
                    use_baseline=use_baseline,
                )
                st.session_state["claimtrace_last_claim"] = claim_text.strip()
                st.session_state["claimtrace_last_result"] = result
            except Exception as exc:
                st.session_state["claimtrace_last_claim"] = claim_text.strip()
                st.session_state["claimtrace_last_result"] = {
                    "status": "error",
                    "error": str(exc),
                }

result = st.session_state.get("claimtrace_last_result")
last_claim = st.session_state.get("claimtrace_last_claim", "")

if result:
    if result.get("status") == "error":
        st.error(f"Verification failed: {result.get('error', 'Unknown error')}")
    else:
        verdict = result.get("verdict", LABEL_NEI)

        try:
            confidence = float(result.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0

        probabilities = result.get("probabilities", {}) or {}
        evidence = result.get("retrieved_evidence", []) or []
        latencies = result.get("latencies", {}) or {}

        verdict_title, verdict_description = VERDICT_DETAILS.get(
            verdict,
            ("Unclassified", "The model returned an unrecognised verdict label."),
        )

        verdict_css = {
            LABEL_SUPPORTED: "verdict-supported",
            LABEL_REFUTED: "verdict-refuted",
            LABEL_NEI: "verdict-nei",
        }.get(verdict, "")

        st.markdown('<hr class="eyebrow-rule">', unsafe_allow_html=True)
        st.markdown(
            '<div class="eyebrow">Verification report</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="section-heading">{html.escape(last_claim)}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="verdict {verdict_css}">
              <div class="verdict-label">Predicted verdict</div>
              <div class="verdict-value">{html.escape(verdict_title)}</div>
              <div class="verdict-description">{html.escape(verdict_description)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        

        st.info(
            f"Model confidence: {confidence:.1%}. "
            "This represents the model's confidence in its prediction, "
            "not a guarantee that the claim is factually correct. "
            "Review the retrieved evidence before drawing a conclusion."
        )

        a, b, c, d = st.columns(4)
        a.metric("Retrieval method", retrieval_method.upper())
        b.metric("Evidence returned", len(evidence))
        c.metric(
            "Retrieval time",
            f"{retrieval_ms:.1f} ms",
        )
        d.metric(
            "Total time",
            f"{total_ms:.1f} ms",
        )

        st.markdown('<hr class="eyebrow-rule">', unsafe_allow_html=True)

        left, right = st.columns([1.05, 1.3], gap="large")

        with left:
            st.markdown(
                '<div class="section-heading">Model assessment</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="section-note">Predicted probability for each possible label.</div>',
                unsafe_allow_html=True,
            )

            prob_df = pd.DataFrame(
                {
                    "Class": [LABEL_SUPPORTED, LABEL_REFUTED, LABEL_NEI],
                    "Probability": [
                        float(probabilities.get(LABEL_SUPPORTED, 0.0) or 0.0),
                        float(probabilities.get(LABEL_REFUTED, 0.0) or 0.0),
                        float(probabilities.get(LABEL_NEI, 0.0) or 0.0),
                    ],
                }
            ).set_index("Class")

            st.bar_chart(prob_df, horizontal=True, x="Probability")
            st.caption(
                f"Verifier reported: "
                f"{result.get('model_type', 'Model information unavailable')}"
            )

        with right:
            st.markdown(
                '<div class="section-heading">Evidence trail</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="section-note">Retrieved corpus passages used during verification.</div>',
                unsafe_allow_html=True,
            )

            if not evidence:
                st.warning("No evidence sentences were retrieved from the current corpus.")
            else:
                for index, item in enumerate(evidence, start=1):
                    doc_id = html.escape(str(item.get("doc_id", "Unknown")))
                    line_num = html.escape(str(item.get("line_num", "—")))
                    text = html.escape(str(item.get("text", "")))

                    try:
                        score = float(item.get("score", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        score = 0.0

                    try:
                        bm25_score = float(item.get("bm25_score", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        bm25_score = 0.0

                    try:
                        semantic_score = float(item.get("semantic_score", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        semantic_score = 0.0

                    st.markdown(
                        f"""
                        <div class="evidence-shell">
                          <div class="evidence-top">
                            <span class="evidence-source">
                              EVIDENCE {index:02d} · {doc_id} · LINE {line_num}
                            </span>
                            <span class="score-pill">Score {score:.4f}</span>
                          </div>
                          <div class="evidence-quote">“{text}”</div>
                          <div class="small-label" style="margin-top:.8rem">
                            BM25 {bm25_score:.3f} &nbsp; / &nbsp;
                            Semantic {semantic_score:.3f}
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.info(
            "Scope note: ClaimTrace can only retrieve evidence present in its current "
            "sample corpus. A missing passage does not mean a claim is false, and a "
            "predicted verdict should be checked against its sources."
        )
        
# ---------- Research workspace ----------
st.markdown('<hr class="eyebrow-rule">', unsafe_allow_html=True)
st.markdown(
    '<div class="eyebrow">Explore the system</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="section-heading">Research workspace</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="section-note">Inspect the method, saved evaluation results, and indexed corpus.</div>',
    unsafe_allow_html=True,
)

tab_method, tab_eval, tab_corpus = st.tabs(
    ["Methodology", "Evaluation results", "Corpus browser"]
)

with tab_method:
    st.markdown("#### A two-stage verification workflow")

    st.markdown(
        """
        **01 — Evidence retrieval**

        - **BM25** ranks passages using keyword overlap.
        - **Semantic retrieval** ranks passages by similarity in meaning.
        - **Hybrid retrieval** combines lexical and semantic ranking signals.

        **02 — Claim verification**

        The verifier compares retrieved evidence with the claim and predicts one of three labels:

        - **SUPPORTED** — evidence is predicted to support the claim.
        - **REFUTED** — evidence is predicted to contradict the claim.
        - **NOT ENOUGH INFO** — available evidence does not establish either conclusion.
        """
    )

    st.caption(
        "Retrieval relevance is not proof of factual correctness. "
        "Check the evidence text and its source."
    )


with tab_eval:
    summary = load_metrics()

    metadata = (
        summary.get("metadata", {})
        if isinstance(summary, dict)
        else {}
    )

    methods_data = (
        normalize_method_metrics(summary.get("methods", {}))
        if isinstance(summary, dict)
        else {}
    )

    sample_sizes = [
        str(values.get("sample_size"))
        for values in methods_data.values()
        if values.get("sample_size") is not None
    ]

    if metadata:
        st.caption(
            f"Saved run: "
            f"{metadata.get('formatted_time', metadata.get('timestamp', 'Time not recorded'))} · "
            f"Evaluation file: {metadata.get('eval_file', 'Not recorded')} · "
            f"Sample size(s): {', '.join(sorted(set(sample_sizes))) or 'Not recorded'}"
        )

    if EVAL_CSV_PATH.exists():
        try:
            evaluation_df = pd.read_csv(EVAL_CSV_PATH)

            st.markdown("#### Evaluation records")
            st.dataframe(
                evaluation_df,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download evaluation CSV",
                data=evaluation_df.to_csv(index=False).encode("utf-8"),
                file_name="claimtrace_eval_results.csv",
                mime="text/csv",
            )

        except (OSError, pd.errors.ParserError, UnicodeError) as exc:
            st.error(f"Could not read the saved evaluation results: {exc}")
    else:
        st.info(
            "No evaluation log found yet. "
            "Run `python scripts/run_evaluation.py` to create one."
        )

    if methods_data:
        rows = []

        for method_name, values in methods_data.items():
            try:
                latency = float(
                    values.get(
                        "total_latency_sec",
                        values.get("avg_latency_sec", 0),
                    )
                    or 0
                ) * 1000
            except (TypeError, ValueError):
                latency = 0.0

            rows.append(
                {
                    "Method": method_name.upper(),
                    "Claims": values.get("sample_size", "—"),
                    "Evidence Recall@5": values.get(
                        "evidence_recall_at_5",
                        values.get("evidence_recall@5", 0),
                    ),
                    "Accuracy": values.get("accuracy", 0),
                    "Macro F1": values.get("macro_f1", 0),
                    "FEVER score": values.get("fever_score", 0),
                    "Average latency (ms)": round(latency, 2),
                }
            )

        st.markdown("#### Saved retrieval-method comparison")
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "These are saved results for the recorded evaluation sample, "
            "not necessarily a full FEVER benchmark."
        )
    else:
        st.info(
            "No saved method metrics were found in "
            "artifacts/metrics_summary.json."
        )


with tab_corpus:
    st.markdown("#### Indexed evidence sentences")
    st.caption(
        f"{len(pipeline.sentences):,} sentences currently available to the retriever."
    )

    try:
        corpus_df = pd.DataFrame(
            [sentence.to_dict() for sentence in pipeline.sentences]
        )

        search_text = st.text_input(
            "Filter corpus text",
            placeholder="Search for a word or phrase…",
        )

        if search_text.strip() and not corpus_df.empty:
            text_columns = [
                column
                for column in ("text", "doc_id")
                if column in corpus_df.columns
            ]

            mask = pd.Series(False, index=corpus_df.index)

            for column in text_columns:
                mask = mask | corpus_df[column].astype(str).str.contains(
                    search_text.strip(),
                    case=False,
                    na=False,
                    regex=False,
                )

            corpus_df = corpus_df[mask]

        st.dataframe(
            corpus_df,
            use_container_width=True,
            hide_index=True,
        )

    except Exception as exc:
        st.error(f"Could not display the corpus: {exc}")


st.markdown(
    '<div class="footer-note">CLAIMTRACE · Evidence-driven claim verification · '
    'Research prototype. Predictions are model outputs and should be independently checked.</div>',
    unsafe_allow_html=True,
)