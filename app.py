#!/usr/bin/env python3
"""
Supply-Chain RAG + RAFT — Hugging Face Spaces demo.
Hosted version: tabs 1, 2, 4 fully live; tab 3 (live inference) shows a notice
because MLX requires Apple Silicon hardware not available on HF Spaces CPU.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Supply-Chain RAG Demo",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent

# ── data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading evaluation data…")
def load_data():
    test_path  = ROOT / "data/raft/test.jsonl"
    preds_path = ROOT / "data/eval/baseline_suite_ff_predictions.json"
    s4_path    = ROOT / "data/eval/s4_per_example.jsonl"
    a1_path    = ROOT / "data/eval/a1_per_example.jsonl"
    metrics_path = ROOT / "data/eval/baseline_suite_ff.json"
    stat_path    = ROOT / "data/eval/stat_tests_ff.json"

    test_events = [json.loads(l) for l in test_path.read_text().strip().split("\n")]
    preds       = json.loads(preds_path.read_text())
    metrics     = json.loads(metrics_path.read_text())

    gt_all  = preds["ground_truth"]
    s0_all  = preds["predictions"]["S0"]
    s4_all  = preds["predictions"]["S4"]
    a1_all  = preds["predictions"].get("A1", s4_all)

    s4_map = {int(json.loads(l)["idx"]): json.loads(l)["out"]
              for l in s4_path.read_text().strip().split("\n")}
    a1_map = {int(json.loads(l)["idx"]): json.loads(l)["out"]
              for l in a1_path.read_text().strip().split("\n")}

    stat = json.loads(stat_path.read_text()) if stat_path.exists() else {}

    return test_events, gt_all, s0_all, s4_all, a1_all, s4_map, a1_map, metrics, stat


def prf(pred, gt):
    ps, gs = set(pred), set(gt)
    if not gs:
        return 0.0, 0.0, 0.0
    tp = len(ps & gs)
    p  = tp / len(ps) if ps else 0.0
    r  = tp / len(gs)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def badge(ticker, correct):
    colour = "#1a7a3c" if correct else "#8b0000"
    bg     = "#d6f0e0" if correct else "#fde8e8"
    mark   = "✓" if correct else "✗"
    return (
        f'<span style="background:{bg};color:{colour};border:1px solid {colour};'
        f'border-radius:4px;padding:2px 6px;margin:2px;display:inline-block;'
        f'font-family:monospace;font-size:0.82rem;">'
        f'{mark} {ticker}</span>'
    )


# ── sidebar ───────────────────────────────────────────────────────────────────
def build_sidebar(test_events):
    st.sidebar.markdown("## 🔗 Supply-Chain RAG Demo")
    st.sidebar.caption("Bhathrinaathan Muthuramalingam Bhanumathi · TCD M.Sc. 2026")
    st.sidebar.divider()

    tickers = sorted({e["primary_ticker"] for e in test_events})
    chosen  = st.sidebar.multiselect("Filter by focal firm", tickers, placeholder="All firms")
    hop1_only = st.sidebar.checkbox("Only events with ≥1 hop-1 affected", value=False)

    filtered = [
        (i, e) for i, e in enumerate(test_events)
        if (not chosen or e["primary_ticker"] in chosen)
        and (not hop1_only or len(e.get("hop1_affected", [])) > 0)
    ]

    if not filtered:
        st.sidebar.warning("No events match filter.")
        return None

    options = {
        f'{e["primary_ticker"]} | {e["filing_date"]} | affected={e["affected_count"]}': i
        for i, e in filtered
    }
    sel_label = st.sidebar.selectbox("Select event", list(options.keys()), index=0)
    sel_idx   = options[sel_label]

    st.sidebar.divider()
    st.sidebar.markdown(f"**Total test events:** {len(test_events)}")
    st.sidebar.markdown(f"**Filtered:** {len(filtered)}")
    return sel_idx


# ── metrics table ─────────────────────────────────────────────────────────────
def render_metrics_table(metrics):
    rows = []
    order  = ["S0", "S1", "S2", "S3", "S4"]
    labels = {
        "S0": "S0 — Sector co-movement",
        "S1": "S1 — LLM-only (no retrieval)",
        "S2": "S2 — LLM + RAG text",
        "S3": "S3 — LLM + RAG + KG",
        "S4": "S4 — RAFT (proposed ★)",
    }
    for sid in order:
        m = metrics["systems"].get(sid, {})
        rows.append({
            "System":    labels.get(sid, sid),
            "Precision": f'{m.get("precision", 0):.3f}',
            "Recall":    f'{m.get("recall",    0):.3f}',
            "F1":        f'{m.get("f1",        0):.3f}',
            "MRR":       f'{m.get("mrr",       0):.3f}',
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ── tab 1: event comparison ───────────────────────────────────────────────────
def render_event_overview(ev, gt, s0_pred, s4_pred, a1_pred, s4_out, a1_out):
    hop1 = ev.get("hop1_affected", [])
    user_msg  = ev["messages"][1]["content"] if len(ev["messages"]) > 1 else ""
    first_line = next((l for l in user_msg.split("\n") if l.startswith("On ")), user_msg[:120])

    st.markdown(
        f"""<div style="background:#f0f4ff;border-left:4px solid #2a5caa;
                        border-radius:6px;padding:1rem 1.2rem;margin-bottom:1rem;">
        <b style="font-size:1.1rem;">{ev['primary_ticker']} — {ev['filing_date']}</b><br/>
        <span style="color:#444;font-size:0.9rem;">{first_line[:200]}</span><br/>
        <span style="color:#666;font-size:0.82rem;">
            Ground truth: <b>{len(gt)}</b> firms affected &nbsp;|&nbsp;
            Hop-1 hits: <b>{len(hop1)}</b>
            {(' (' + ', '.join(hop1[:4]) + ')') if hop1 else ''}
        </span></div>""",
        unsafe_allow_html=True,
    )

    col_labels = [
        ("S0",   "Sector baseline",      s0_pred),
        ("S1–S3","Base LLM (A1 proxy)",  a1_pred),
        ("S4 ★", "RAFT (proposed)",      s4_pred),
        ("GT",   "Ground truth",         gt),
    ]
    cols = st.columns(4)
    for col, (sid, title, pred) in zip(cols, col_labels):
        with col:
            is_gt = (sid == "GT")
            p, r, f1 = (1.0, 1.0, 1.0) if is_gt else prf(pred, gt)
            st.markdown(f"**{sid}** — {title}")
            st.caption(
                f"P={p:.2f}  R={r:.2f}  F1={f1:.2f}  ({len(pred)} firms)"
                if not is_gt else f"{len(gt)} affected firms"
            )
            if not is_gt:
                badges = "".join(badge(t, t in set(gt)) for t in pred)
                if len(pred) > 30:
                    badges += f'<span style="color:#888;font-size:0.8rem;"> +{len(pred)-30} more</span>'
            else:
                badges = "".join(
                    f'<span style="background:#e8f5e9;color:#1a7a3c;border:1px solid #1a7a3c;'
                    f'border-radius:4px;padding:2px 6px;margin:2px;display:inline-block;'
                    f'font-family:monospace;font-size:0.82rem;">{t}</span>'
                    for t in sorted(pred)[:30]
                )
            st.markdown(
                f'<div style="min-height:120px;max-height:320px;overflow-y:auto;'
                f'padding:4px;border:1px solid #ddd;border-radius:6px;">{badges}</div>',
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### S4 — RAFT Model Reasoning")
    if s4_out:
        st.text_area("S4 output (RAFT, QLoRA Kaggle adapter)", value=s4_out,
                     height=200, disabled=True)
    else:
        st.info("S4 model output not available for this event.")

    if a1_out:
        with st.expander("A1 — Base model output (for comparison)"):
            st.text_area("A1 output (no RAFT adapter)", value=a1_out,
                         height=160, disabled=True)


# ── tab 2: aggregate results ──────────────────────────────────────────────────
def render_aggregate(metrics, stat):
    st.subheader("Five-system comparison (n=292 test events, FF benchmark)")
    render_metrics_table(metrics)

    st.divider()
    st.markdown("#### Statistical tests")
    tests = {
        "S4 vs S0 (bootstrap ΔF1)": stat.get("S4_vs_S0", {}),
        "S4 vs A1 (bootstrap ΔF1)": stat.get("S4_vs_A1", {}),
    }
    for label, t in tests.items():
        if t:
            delta  = t.get("delta_f1", t.get("delta", 0))
            p      = t.get("p_two_sided", t.get("p", 1))
            sig    = "★ significant" if p < 0.05 else "not significant"
            colour = "#d32f2f" if p < 0.05 else "#555"
            st.markdown(
                f"**{label}**: ΔF1 = {delta:+.4f} &nbsp; p = {p:.4f} "
                f'<span style="color:{colour}">({sig})</span>',
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### Gate L4 — KG hop-1 contagion signal (FF, conditional)")
    st.markdown("""
| Metric | Value |
|--------|-------|
| Events in conditional corpus | 1,677 |
| Firm-event pairs | 245,579 |
| Hop-1 lift vs unconnected | **+1.44 pp** |
| 95% CI | [+0.10, +2.88] |
| p (event-clustered bootstrap) | **0.016** ★ |

The knowledge graph hop-1 signal is statistically significant (α=0.05).
`joint_venture_with`: +10.15 pp (BH-corrected significant, n=285 pairs).
""")

    st.divider()
    st.markdown("#### RAFT training summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training steps", "276")
    c2.metric("Final loss", "0.221")
    c3.metric("Adapter size", "80 MB")
    c4.metric("Hardware", "Kaggle T4×2")


# ── tab 3: live inference notice ──────────────────────────────────────────────
def render_live_inference_notice():
    st.info(
        "**Live inference is not available in this hosted demo.**\n\n"
        "The RAFT adapter runs on `mlx-lm` (Apple Silicon). "
        "To run it locally, clone the repo and follow the instructions in the README:\n\n"
        "```bash\n"
        "git clone https://github.com/Bhathrinaathan/supply-chain-kg-rag\n"
        "cd supply-chain-kg-rag\n"
        "source .venv_mlx/bin/activate\n"
        "streamlit run demo_live.py\n"
        "```\n\n"
        "The pre-computed RAFT outputs shown in **Tab 1** were generated by running this adapter "
        "on all 292 test events on an M4 MacBook Air."
    )
    st.markdown(
        "**Model:** [`Bhathrinaathan/raft-supply-chain-llama3`](https://huggingface.co/Bhathrinaathan/raft-supply-chain-llama3)"
    )


# ── tab 4: KG context ─────────────────────────────────────────────────────────
def render_kg_context(ev):
    hop1 = ev.get("hop1_affected", [])
    st.markdown("#### Knowledge graph context")
    st.markdown(f"**Focal firm:** `{ev['primary_ticker']}` on {ev['filing_date']}\n\n"
                "**Hop-1 firms in the KG** that were also materially affected (|SCAR| > 1.5σ, [0,+5]d):")
    if hop1:
        for t in hop1:
            st.markdown(f"- `{t}` — direct KG neighbour, affected ✓")
    else:
        st.markdown("_No hop-1 KG neighbours were affected in this event._")

    st.markdown("---")
    st.markdown("""
The **7 KG edge types** used for hop-expansion:

| Edge type | Count | Source |
|---|---|---|
| `supplier_of` | 633 | Apple PDFs, EDGAR |
| `customer_of` | 634 | EDGAR ASC 280 |
| `competitor_of` | 191 | EDGAR 10-K, manual |
| `partner_of` | 53 | Press releases, manual |
| `joint_venture_with` | 33 | EDGAR, manual |
| `subsidiary_of` | 867 | Wikidata |
| `parent_of` | 199 | Wikidata |
| **Total** | **2,610** | — |

**Audit:** GATE 1 PASS (0 edges missing source_url) · GATE 2 PASS (time-filtered)
""")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    test_events, gt_all, s0_all, s4_all, a1_all, s4_map, a1_map, metrics, stat = load_data()

    sel_idx = build_sidebar(test_events)
    if sel_idx is None:
        st.stop()

    ev      = test_events[sel_idx]
    gt      = gt_all[sel_idx]
    s0_pred = s0_all[sel_idx]
    s4_pred = s4_all[sel_idx]
    a1_pred = a1_all[sel_idx]
    s4_out  = s4_map.get(sel_idx, "")
    a1_out  = a1_map.get(sel_idx, "")

    st.title("Supply-Chain RAG + RAFT — Demo")
    st.caption("Bhathrinaathan Muthuramalingam Bhanumathi · TCD M.Sc. Dissertation 2026")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Event Comparison",
        "📈 Aggregate Results",
        "▶ Live Inference",
        "🔗 KG Context",
    ])

    with tab1:
        render_event_overview(ev, gt, s0_pred, s4_pred, a1_pred, s4_out, a1_out)
    with tab2:
        render_aggregate(metrics, stat)
    with tab3:
        render_live_inference_notice()
    with tab4:
        render_kg_context(ev)


if __name__ == "__main__":
    main()
