"""Streamlit dashboard for local, non-networked phishing URL checks."""

from __future__ import annotations

import json
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

from predict import predict_url


PROJECT_DIR = Path(__file__).resolve().parent
METRICS_PATH = PROJECT_DIR / "models" / "metrics.json"
CONFUSION_MATRIX_PATH = PROJECT_DIR / "models" / "confusion_matrix.png"
FEATURE_LABELS = {
    "url_length": "URL length",
    "dot_count": "Dots",
    "hyphen_count": "Hyphens",
    "special_char_count": "Special characters",
    "has_ip_address": "IP address in hostname",
    "suspicious_word_count": "Suspicious terms",
    "subdomain_count": "Subdomains",
    "uses_https": "Uses HTTPS",
    "is_shortened_url": "Known URL shortener",
    "has_at_symbol": "Contains @ symbol",
    "digit_count": "Digits",
    "query_parameter_count": "Query parameters",
    "path_length": "Path length",
    "hostname_length": "Hostname length",
    "has_port": "Explicit port",
    "has_fragment": "URL fragment",
    "percent_encoded_count": "Percent-encoded characters",
}

st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #e8f0fb;
        --muted: #91a4bc;
        --teal: #38d6c0;
        --panel: rgba(17, 31, 50, .82);
        --line: rgba(148, 174, 204, .15);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(24, 103, 133, .20), transparent 36%),
            linear-gradient(145deg, #07111f 0%, #0b1727 52%, #0a1320 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: rgba(7, 16, 29, .88);
        border-right: 1px solid var(--line);
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }
    .brand { color: var(--teal); font-size: .78rem; font-weight: 750;
             letter-spacing: .17em; text-transform: uppercase; }
    .hero-title { color: var(--ink); font-size: clamp(2rem, 4vw, 3.1rem);
                  line-height: 1.08; letter-spacing: -.04em; font-weight: 760;
                  margin: .5rem 0 .75rem; }
    .hero-copy { color: var(--muted); font-size: 1.04rem; max-width: 720px; }
    .eyebrow { color: var(--teal); font-size: .74rem; text-transform: uppercase;
               letter-spacing: .15em; font-weight: 750; }
    .panel-title { color: var(--ink); font-size: 1.13rem; font-weight: 700;
                   margin: 0 0 .25rem; }
    .panel-copy { color: var(--muted); font-size: .9rem; }
    .safe-note { border: 1px solid rgba(56, 214, 192, .22);
                 background: rgba(56, 214, 192, .055); border-radius: 12px;
                 padding: .8rem 1rem; color: #b8d5d7; font-size: .88rem; }
    .result-card { border: 1px solid var(--line); background: var(--panel);
                   border-radius: 16px; padding: 1.2rem 1.35rem; margin: .65rem 0 1rem; }
    .result-label { color: var(--ink); font-size: 1.4rem; font-weight: 750; }
    .result-detail { color: var(--muted); margin-top: .25rem; font-size: .9rem; }
    div[data-testid="stMetric"] {
        background: rgba(17, 31, 50, .72); border: 1px solid var(--line);
        border-radius: 14px; padding: .9rem 1rem;
    }
    div[data-testid="stMetricLabel"] { color: var(--muted); }
    div[data-testid="stMetricValue"] { color: var(--ink); }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #13a995, #20c5ad);
        color: #06151b; border: 0; font-weight: 750; min-height: 2.9rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(100deg, #20c5ad, #4de0c8); color: #06151b;
    }
    hr { border-color: var(--line); }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="brand">◈ Threat intelligence lab</div>', unsafe_allow_html=True)
    st.title("URL Sentinel")
    st.caption("Machine-learning assisted phishing triage")
    st.divider()
    st.markdown("### About this project")
    st.write(
        "A Python portfolio project that extracts 17 characteristics from a URL "
        "and classifies it with a trained Random Forest model."
    )
    st.markdown("**Dataset**")
    st.caption("UCI PhiUSIIL Phishing URL Dataset · URL-string features only")
    st.markdown("**Privacy & safety**")
    st.caption(
        "URLs are parsed locally. The app does not visit them, fetch page content, "
        "or execute remote code."
    )
    st.divider()
    st.caption("A prediction is a screening signal—not a safety guarantee.")

st.markdown('<div class="brand">URL threat analysis · local model</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Phishing URL<br>Detection</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-copy">Assess suspicious URL patterns with a locally trained '
    "machine-learning model. Analyze the address—not the website.</p>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="safe-note">🛡️ &nbsp; <strong>Safe by design:</strong> this tool never opens '
    "or contacts the URL you submit. Results are indicators and should be verified "
    "with trusted security tools.</div>",
    unsafe_allow_html=True,
)

st.write("")
input_column, guidance_column = st.columns([1.55, 1], gap="large")
with input_column:
    st.markdown('<div class="eyebrow">01 / Analyze a URL</div>', unsafe_allow_html=True)
    st.markdown("### URL analysis")
    st.markdown(
        '<p class="panel-copy">Paste a full web address. If the scheme is omitted, '
        "HTTPS is assumed.</p>",
        unsafe_allow_html=True,
    )
    with st.form("url_analysis_form", clear_on_submit=False):
        url_input = st.text_input(
            "Website URL",
            placeholder="https://example.com/account",
            label_visibility="collapsed",
            help="Only the URL string is analyzed; the destination is never opened.",
        )
        analyze = st.form_submit_button(
            "Analyze URL  →",
            type="primary",
            width="stretch",
        )
with guidance_column:
    st.markdown('<div class="eyebrow">How it works</div>', unsafe_allow_html=True)
    st.markdown("### Inspect. Classify. Verify.")
    st.markdown(
        """
        <p class="panel-copy">
        The detector checks URL length, hostname structure, suspicious terms,
        IP addresses, URL shorteners, and other patterns. The classifier cannot
        inspect page content, reputation, or live redirects.
        </p>
        """,
        unsafe_allow_html=True,
    )

if analyze:
    st.session_state.pop("latest_result", None)
    if not url_input.strip():
        st.error("Enter a URL before selecting Analyze URL.")
    else:
        try:
            result = predict_url(url_input)
        except ValueError as error:
            st.error(str(error))
        except FileNotFoundError as error:
            st.error(f"Model unavailable: {error}")
        except (KeyError, OSError) as error:
            st.error(f"Could not analyze this URL: {error}")
        else:
            if "history" not in st.session_state:
                st.session_state.history = []
            result["checked_at"] = datetime.now().strftime("%H:%M:%S")
            st.session_state.history.insert(0, result)
            st.session_state.history = st.session_state.history[:20]
            st.session_state.latest_result = result

if result := st.session_state.get("latest_result"):
    st.divider()
    st.markdown('<div class="eyebrow">02 / Analysis result</div>', unsafe_allow_html=True)
    result_column, score_column = st.columns([1.5, 1], gap="large")
    if result["label"] == 0:
        category = "Potentially phishing"
        icon = "⚠️"
        risk_detail = (
            "The classifier flagged this URL. Verify it independently; this is not proof "
            "that the destination is malicious."
        )
    else:
        category = "Classified as legitimate"
        icon = "✓"
        risk_detail = (
            "This is the classifier's label, not a verification of the destination's safety."
        )
    with result_column:
        st.markdown(
            f'<div class="result-card"><div class="eyebrow">Model classification</div>'
            f'<div class="result-label">{icon} &nbsp; {category}</div>'
            f'<div class="result-detail">{escape(result["url"])}</div>'
            f'<div class="result-detail">{risk_detail}</div></div>',
            unsafe_allow_html=True,
        )
    with score_column:
        st.metric("Risk level", result["risk"])
        st.progress(
            result["phishing_probability"],
            text="Model phishing score (not calibrated)",
        )

    feature_column, feature_summary_column = st.columns([1.35, 1], gap="large")
    with feature_column:
        st.markdown("### URL feature analysis")
        st.caption("Numeric signals extracted from the submitted URL")
        st.dataframe(
            [
                {
                    "URL feature": FEATURE_LABELS.get(key, key),
                    "Value": value,
                }
                for key, value in result["features"].items()
            ],
            hide_index=True,
            width="stretch",
            height=420,
        )
    with feature_summary_column:
        st.markdown("### Key signals")
        features = result["features"]
        signal_rows = [
            ("Hostname uses an IP address", bool(features["has_ip_address"])),
            ("Contains suspicious terms", bool(features["suspicious_word_count"])),
            ("Uses a known URL shortener", bool(features["is_shortened_url"])),
            ("Contains an @ symbol", bool(features["has_at_symbol"])),
            ("Uses HTTPS", bool(features["uses_https"])),
        ]
        for description, active in signal_rows:
            indicator = "Detected" if active else "Not detected"
            st.write(f"{'🔎' if active else '·'} **{description}** — {indicator}")
        st.caption(
            "A missing signal is not evidence that a URL or website is safe."
        )

st.divider()
performance_column, history_column = st.columns([1, 1.25], gap="large")
with performance_column:
    st.markdown('<div class="eyebrow">03 / Model quality</div>', unsafe_allow_html=True)
    st.markdown("### Model performance")
    if METRICS_PATH.is_file():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            evaluation = metrics["evaluation"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            st.error(f"Could not read saved evaluation metrics: {error}")
        else:
            st.caption(
                f"UCI PhiUSIIL · {metrics['test_rows']:,} held-out URLs · "
                "latest training run"
            )
            metric_columns = st.columns(2)
            metric_columns[0].metric("Accuracy", f"{evaluation['accuracy']:.1%}")
            metric_columns[1].metric(
                "Phishing precision", f"{evaluation['precision_phishing']:.1%}"
            )
            metric_columns[0].metric("Phishing recall", f"{evaluation['recall_phishing']:.1%}")
            metric_columns[1].metric("Phishing F1-score", f"{evaluation['f1_phishing']:.1%}")
            if CONFUSION_MATRIX_PATH.is_file():
                st.image(
                    str(CONFUSION_MATRIX_PATH),
                    caption="Confusion matrix · held-out test set",
                    width="stretch",
                )
    else:
        st.info("Train the model first with `python train_model.py`.")

with history_column:
    st.markdown('<div class="eyebrow">04 / Current session</div>', unsafe_allow_html=True)
    st.markdown("### Prediction history")
    history = st.session_state.get("history", [])
    if history:
        st.dataframe(
            [
                {
                    "Time": item["checked_at"],
                    "URL": item["url"],
                    "Classification": (
                        "Potentially phishing"
                        if item["label"] == 0
                        else "Classified as legitimate"
                    ),
                    "Risk": item["risk"],
                    "Model phishing score": f"{item['phishing_probability']:.1%}",
                }
                for item in history
            ],
            hide_index=True,
            width="stretch",
        )
        if st.button("Clear session history", type="secondary"):
            st.session_state.history = []
            st.session_state.pop("latest_result", None)
            st.rerun()
    else:
        st.info("URLs you analyze will appear here. History is kept only for this session.")

st.divider()
st.markdown(
    '<p class="panel-copy">About this project · Python · scikit-learn Random Forest · '
    "Streamlit · UCI PhiUSIIL dataset</p>",
    unsafe_allow_html=True,
)
