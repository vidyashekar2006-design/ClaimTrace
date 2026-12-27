
"""
ClaimTrace — Evidence-Driven Claim Verification
Editorial-style Streamlit interface.

Run locally:
    python -m streamlit run app.py
"""

import html
import json
import sys
import subprocess
from pathlib import Path
from dotenv import load_dotenv

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from src.web_verification_pipeline import verify_web_claim
from src.claim_decomposer import decompose_claim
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

    @media (max-width: 700px) {
        .block-container {
            padding: 1rem 1rem 3rem 1rem;
        }

        .hero-title {
            font-size: 2.45rem;
        }

        .evidence-shell {
            padding: .9rem;
        }

        .verdict-value {
            font-size: 1.6rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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
        help="Choose how ClaimTrace ranks passages retrieved from live web sources.",
    )

    top_k = st.slider(
        "Evidence sentences to retrieve",
        min_value=1,
        max_value=10,
        value=5,
    )

    st.caption("Verifier: DeBERTa-v3 MNLI · FEVER · ANLI")

    st.markdown("---")
    st.markdown(
        '<div class="eyebrow">Live evidence retrieval</div>',
        unsafe_allow_html=True,
    )
    st.caption("Searches accessible public web sources for each submitted claim.")
    st.caption("Coverage and webpage extraction vary by source.")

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
        st.metric(
            "Macro F1",
            safe_number(current_metrics.get("macro_f1")),
        )

        st.caption(
            f"Dataset: {metrics.get('dataset', 'Not recorded')} · "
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
        with st.spinner("Searching live web sources and analysing evidence..."):
            try:
                result = verify_web_claim(
                    claim=claim_text.strip(),
                    top_k=top_k,
                    retrieval_method=retrieval_method,
                )
                st.session_state["claimtrace_last_claim"] = claim_text.strip()
                st.session_state["claimtrace_last_result"] = result
                st.session_state["claimtrace_last_method"] = retrieval_method
            except Exception as exc:
                st.session_state["claimtrace_last_claim"] = claim_text.strip()
                st.session_state["claimtrace_last_result"] = {
                    "status": "error",
                    "error": str(exc),
                }

result = st.session_state.get("claimtrace_last_result")
last_claim = st.session_state.get("claimtrace_last_claim", "")
last_method = st.session_state.get("claimtrace_last_method", retrieval_method)

if result:
    if result.get("status") == "error":
        st.error(f"Verification failed: {result.get('error', 'Unknown error')}")
    else:
        verdict = result.get("label", result.get("verdict", LABEL_NEI))
        confidence = float(result.get("confidence", 0.0) or 0.0)
        evidence = result.get("evidence", []) or []
        evidence_verification = result.get("evidence_verification", []) or []
        aggregation = result.get("aggregation", {}) or {}

        probabilities = {
            LABEL_SUPPORTED: float(aggregation.get("support_score", 0.0) or 0.0),
            LABEL_REFUTED: float(aggregation.get("refute_score", 0.0) or 0.0),
            LABEL_NEI: float(aggregation.get("nei_score", 0.0) or 0.0),
        }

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
            '<div class="eyebrow">Live verification report</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="section-heading">{html.escape(last_claim)}</div>',
            unsafe_allow_html=True,
        )

        decomposition = result.get("decomposition") or decompose_claim(last_claim)
        subclaim_results = result.get("subclaim_results", []) or []
        with st.expander("Claim decomposition · inspect independently checkable parts", expanded=True):
            if decomposition.get("is_compound"):
                st.caption("ClaimTrace identified separate clauses and verified each one independently.")
            else:
                st.caption("No unambiguous compound-clause boundary was found. The original claim is kept intact.")
            for part in decomposition.get("subclaims", []):
                matching = next((x for x in subclaim_results if x.get("id") == part.get("id")), {})
                part_label = matching.get("display_verdict", "Pending / not separately reported")
                st.markdown(f"**{part.get('id', 'CLAIM')}** — {html.escape(part.get('text', ''))}")
                if matching:
                    st.caption(f"Subclaim verdict: {part_label} · Model score: {float(matching.get('confidence', 0.0) or 0.0):.1%}")
            st.caption("Decomposition is conservative and rule-based; ambiguous clauses are left together rather than guessed.")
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
        st.caption(
            f"Model confidence: {confidence:.1%}. This is the model's confidence "
            "in its prediction, not a calibrated probability that the claim is true."
        )

        a, b, c, d = st.columns(4)
        a.metric("Retrieval method", last_method.upper())
        b.metric("Evidence passages", result.get("total_evidence", len(evidence)))
        c.metric("Verified passages", result.get("verified_evidence", len(evidence_verification)))
        d.metric("Unique source domains", aggregation.get("unique_domains", "—"))

        st.markdown('<hr class="eyebrow-rule">', unsafe_allow_html=True)
        left, right = st.columns([1.05, 1.3], gap="large")

        with left:
            st.markdown(
                '<div class="section-heading">Model assessment</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="section-note">Aggregated NLI scores across retrieved evidence.</div>',
                unsafe_allow_html=True,
            )
            if decomposition.get("is_compound") and subclaim_results:
                st.caption("Each component has its own evidence retrieval and NLI assessment. The overall verdict follows the conservative all-components policy.")
                subclaim_frame = pd.DataFrame([
                    {
                        "Subclaim": item.get("id", ""),
                        "Verdict": item.get("display_verdict", "NOT ENOUGH INFO"),
                        "Model score": float(item.get("confidence", 0.0) or 0.0),
                    }
                    for item in subclaim_results
                ])
                st.dataframe(subclaim_frame, hide_index=True, use_container_width=True)
            else:
                prob_df = pd.DataFrame(
                    {
                        "Class": [LABEL_SUPPORTED, LABEL_REFUTED, LABEL_NEI],
                        "Score": [
                            probabilities[LABEL_SUPPORTED],
                            probabilities[LABEL_REFUTED],
                            probabilities[LABEL_NEI],
                        ],
                    }
                ).set_index("Class")
                st.bar_chart(prob_df, horizontal=True, x="Score")
            st.caption("Verifier: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
            st.caption(
                f"Aggregation status: {aggregation.get('status', 'Not reported')}"
            )

        with right:
            st.markdown(
                '<div class="section-heading">Evidence trail</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="section-note">Live web passages analysed by the verifier.</div>',
                unsafe_allow_html=True,
            )

            if result.get("subclaim_reports"):
                for subreport in result.get("subclaim_reports", []):
                    with st.expander(f"{subreport.get('id', 'Subclaim')} · {subreport.get('claim', '')}"):
                        nested = subreport.get("report", {}) or {}
                        nested_items = nested.get("evidence_verification", []) or []
                        if not nested_items:
                            st.warning("No evidence passages were successfully verified for this component.")
                        for index, item in enumerate(nested_items, start=1):
                            st.markdown(f"**{index}. {html.escape(str(item.get('title') or 'Web source'))}**")
                            st.write(str(item.get("evidence") or ""))
                            if str(item.get("url") or "").startswith(("https://", "http://")):
                                st.markdown(f"[Open original source]({item.get('url')})")
            elif not evidence_verification:
                st.warning("No evidence passages were successfully verified.")
            else:
                for index, item in enumerate(evidence_verification, start=1):
                    title = str(item.get("title") or f"Web source {index}")
                    url = str(item.get("url") or "")
                    source = str(item.get("source") or "")
                    passage = str(item.get("evidence") or "")
                    label = str(item.get("label") or LABEL_NEI)
                    score = float(item.get("retrieval_score", 0.0) or 0.0)
                    item_confidence = float(item.get("confidence", 0.0) or 0.0)

                    st.markdown(
                        f"""
                        <div class="evidence-shell">
                          <div class="evidence-top">
                            <span class="evidence-source">
                              EVIDENCE {index:02d} · {html.escape(source or title)}
                            </span>
                            <span class="score-pill">{html.escape(label)} · {item_confidence:.1%}</span>
                          </div>
                          <div style="font-weight:600;margin:.45rem 0">
                            {html.escape(title)}
                          </div>
                          <div class="evidence-quote">{html.escape(passage)}</div>
                          <div class="small-label" style="margin-top:.8rem">
                            Retrieval relevance score: {score:.4f}
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if url.startswith(("https://", "http://")):
                        st.markdown(f"[Open original source]({url})")

        errors = result.get("errors", []) or []
        if errors:
            with st.expander("Investigation warnings"):
                for error in errors:
                    st.write(str(error))

        st.info(
            "Scope note: ClaimTrace searches accessible public web sources and "
            "analyses the evidence it can retrieve. Search coverage, source quality "
            "and webpage extraction vary. Missing evidence does not prove a claim "
            "false. Model predictions should be independently checked against "
            "the original sources."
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
    ["Methodology", "Evaluation results", "Live evidence browser"]
)

with tab_method:
    st.markdown("#### A two-stage verification workflow")

    st.markdown(
        """
        **01 — Evidence retrieval**

        - **BM25** ranks live-web passages using keyword overlap.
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
    st.markdown("### Run a fresh benchmark")

    if st.button("Run Fresh Evaluation", type="primary", key="run_fresh_evaluation"):
        with st.spinner("Running BM25, semantic and hybrid evaluations..."):
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "run_evaluation.py"),
                        "--mode",
                        "quick",
                    ],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=900,
                )

                if result.returncode == 0:
                    st.success("Fresh evaluation completed!")
                    if result.stdout:
                        st.code(result.stdout)
                    st.rerun()
                else:
                    st.error("Evaluation failed.")
                    if result.stdout:
                        st.code(result.stdout)
                    if result.stderr:
                        st.code(result.stderr)

            except subprocess.TimeoutExpired:
                st.error("Evaluation timed out. Please try again.")
            except OSError as exc:
                st.error(f"Could not start evaluation: {exc}")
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

if isinstance(summary, dict) and summary:
    st.caption(
        f"Saved run: {summary.get('generated_at', 'Time not recorded')} · "
        f"Dataset: {summary.get('dataset', 'Not recorded')} · "
        f"Mode: {summary.get('mode', 'Not recorded')} · "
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
        "avg_total_latency_sec",
        values.get(
            "total_latency_sec",
            values.get("avg_latency_sec", 0),
        ),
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
    st.markdown("#### Sources from the latest investigation")
    latest_result = st.session_state.get("claimtrace_last_result", {})
    latest_sources = latest_result.get("evidence_verification", []) if isinstance(latest_result, dict) else []

    if not latest_sources:
        st.info("Submit a claim to populate this browser with its retrieved web evidence.")
    else:
        source_rows = []
        for item in latest_sources:
            source_rows.append({
                "Title": item.get("title", "Untitled source"),
                "Source": item.get("source", ""),
                "Verdict": item.get("label", LABEL_NEI),
                "NLI confidence": item.get("confidence", 0.0),
                "URL": item.get("url", ""),
                "Evidence": item.get("evidence", ""),
            })

        sources_df = pd.DataFrame(source_rows)
        filter_text = st.text_input(
            "Filter sources or evidence",
            placeholder="Search titles, domains or passage text...",
            key="live_evidence_filter",
        )

        if filter_text.strip():
            searchable = sources_df.astype(str).apply(
                lambda column: column.str.contains(
                    filter_text.strip(), case=False, regex=False, na=False
                )
            ).any(axis=1)
            sources_df = sources_df[searchable]

        st.dataframe(
            sources_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "URL": st.column_config.LinkColumn("Source link"),
                "NLI confidence": st.column_config.NumberColumn(
                    "NLI confidence", format="%.1%%"
                ),
            },
        )

st.markdown(
    '<div class="footer-note">CLAIMTRACE · Evidence-driven claim verification · '
    'Research prototype. Predictions are model outputs and should be independently checked.</div>',
    unsafe_allow_html=True,
)