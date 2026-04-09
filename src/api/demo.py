"""Streamlit demo for Halluscope — real-time hallucination detection.

Usage:
    streamlit run src/api/demo.py
"""

from __future__ import annotations

import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Halluscope", page_icon="🔬", layout="wide")

st.title("Halluscope")
st.caption("Internal hallucination detection via transformer probes — no retrieval needed")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=API_URL)
    max_tokens = st.slider("Max new tokens", 32, 512, 256)

    st.divider()
    st.markdown("**Legend**")
    st.markdown(
        '<span style="background:#2d5a2d;padding:2px 8px;border-radius:4px">Grounded (&lt;0.4)</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span style="background:#5a5a2d;padding:2px 8px;border-radius:4px">Uncertain (0.4–0.7)</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span style="background:#5a2d2d;padding:2px 8px;border-radius:4px">Hallucinated (&gt;0.7)</span>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

question = st.text_area("Ask a question", height=100, placeholder="e.g. What year was the Eiffel Tower built?")

if st.button("Analyze", type="primary", disabled=not question.strip()):
    with st.spinner("Running model + probe..."):
        try:
            resp = requests.post(
                f"{api_url}/analyze",
                json={"question": question.strip(), "max_new_tokens": max_tokens},
                timeout=120,
            )
            resp.raise_for_status()
        except requests.ConnectionError:
            st.error(f"Cannot connect to API at {api_url}. Is the server running?")
            st.stop()
        except requests.HTTPError as e:
            st.error(f"API error: {e.response.status_code} — {e.response.text}")
            st.stop()

    data = resp.json()
    sentences = data["sentences"]

    # --- Highlighted response ---
    st.subheader("Response")

    html_parts: list[str] = []
    for s in sentences:
        prob = s["hallucination_prob"]
        if prob >= 0.7:
            bg = "#5a2d2d"
            border = "#ff4444"
        elif prob >= 0.4:
            bg = "#5a5a2d"
            border = "#ffaa00"
        else:
            bg = "#2d5a2d"
            border = "#44ff44"

        tooltip = f"P(hallucination) = {prob:.2%}"
        html_parts.append(
            f'<span title="{tooltip}" style="'
            f"background:{bg};"
            f"border-left:3px solid {border};"
            f"padding:4px 8px;"
            f"margin:2px 0;"
            f"border-radius:4px;"
            f"display:inline-block;"
            f"line-height:1.6;"
            f'">{s["text"]}</span> '
        )

    st.markdown(
        f'<div style="font-size:1.1em;line-height:2">{"".join(html_parts)}</div>',
        unsafe_allow_html=True,
    )

    # --- Metrics row ---
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Overall hallucination", f"{data['overall_hallucination_prob']:.1%}")
    col2.metric("Sentences", len(sentences))
    col3.metric("Latency", f"{data['latency_ms']:.0f} ms")

    # --- Per-sentence confidence bar chart ---
    st.subheader("Per-sentence hallucination probability")

    import altair as alt
    import pandas as pd

    chart_data = pd.DataFrame([
        {
            "Sentence": f"S{i+1}: {s['text'][:50]}{'…' if len(s['text']) > 50 else ''}",
            "Probability": s["hallucination_prob"],
            "Label": s["label"],
            "order": i,
        }
        for i, s in enumerate(sentences)
    ])

    color_scale = alt.Scale(
        domain=["grounded", "uncertain", "hallucinated"],
        range=["#44bb44", "#ddaa00", "#ee4444"],
    )

    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), title="P(hallucination)"),
            y=alt.Y("Sentence:N", sort=alt.EncodingSortField(field="order"), title=None),
            color=alt.Color("Label:N", scale=color_scale, legend=alt.Legend(title="Verdict")),
            tooltip=["Sentence", "Probability", "Label"],
        )
        .properties(height=max(len(sentences) * 40, 120))
    )

    # Threshold lines
    rules = (
        alt.Chart(pd.DataFrame({"x": [0.4, 0.7], "label": ["uncertain", "hallucinated"]}))
        .mark_rule(strokeDash=[4, 4], opacity=0.5)
        .encode(x="x:Q", color=alt.value("#888"))
    )

    st.altair_chart(chart + rules, use_container_width=True)

    # --- Expandable raw JSON ---
    with st.expander("Raw API response"):
        st.json(data)
