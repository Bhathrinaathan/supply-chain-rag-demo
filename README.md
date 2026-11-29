---
title: Supply-Chain RAG + RAFT Demo
emoji: 🔗
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.35.0
app_file: app.py
pinned: false
license: mit
---

# Supply-Chain RAG + RAFT — Interactive Demo

Interactive demo for the M.Sc. dissertation:
**"Relationship-Aware RAG and RAFT for Stock-Market Impact Analysis"**
Bhathrinaathan Muthuramalingam Bhanumathi · Trinity College Dublin · 2026

## What you can do here

- **Tab 1 — Event Comparison:** Pick any of 292 test-split SEC 8-K events, see which firms
  each system predicted as affected, and compare predictions to ground truth side-by-side.
- **Tab 2 — Aggregate Results:** Full metrics table (Precision / Recall / F1 / MRR) for all
  5 systems, statistical test results, and training summary.
- **Tab 3 — Live Inference:** Instructions for running the RAFT adapter locally on Apple Silicon.
- **Tab 4 — KG Context:** The knowledge graph hop-1 neighbours and edge-type breakdown.

## Companion resources

- **Model:** [`Bhathrinaathan/raft-supply-chain-llama3`](https://huggingface.co/Bhathrinaathan/raft-supply-chain-llama3)
- **Code:** [`github.com/Bhathrinaathan/supply-chain-kg-rag`](https://github.com/Bhathrinaathan/supply-chain-kg-rag)
