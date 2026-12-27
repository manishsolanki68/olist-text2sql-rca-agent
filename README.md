# Enterprise Text-to-SQL & Root-Cause Analysis Agent (Olist E-Commerce)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Analytical_SQL-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Self--Correcting_Agent-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Model_Weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)

An end-to-end analytics and decision-intelligence system built on the **Olist Brazilian E-Commerce** relational dataset (99,441 orders across 9 normalized tables). It combines a **LangGraph self-correcting Text-to-SQL & Root-Cause Analysis (RCA) agent** over **DuckDB** with a **LightGBM + CatBoost + XGBoost late-delivery risk model** and **SHAP explainability** hosted on **Hugging Face Hub**.

> **Live Demo:** [Open Live Streamlit App](https://olist-text2sql-rca-agent-4wvb9ovrrune5hpgd82tuy.streamlit.app/)  
> **Model Weights & Artifacts:** [Hugging Face Hub — olist-rca-models](https://huggingface.co/manishsolanki68/olist-rca-models)

## App Preview

<img width="1354" height="549" alt="image" src="https://github.com/user-attachments/assets/59f464d0-178f-4006-9829-22c12c3490cf" />
<img width="1358" height="596" alt="image" src="https://github.com/user-attachments/assets/21618b10-adba-44ba-8296-652b9ba662c2" />
<img width="1354" height="546" alt="image" src="https://github.com/user-attachments/assets/5a149aab-4d21-4a4b-a4ef-4180471e30c6" />
<img width="1352" height="495" alt="image" src="https://github.com/user-attachments/assets/f0f51af9-c648-410b-a225-6da45ed2d81d" />
<img width="1358" height="550" alt="image" src="https://github.com/user-attachments/assets/819bc6dc-cb92-42ba-8da0-8e2a4c8e026e" />
<img width="1357" height="553" alt="image" src="https://github.com/user-attachments/assets/72de8215-367a-472c-8ac5-f5d2a65c3c59" />


## Architecture

```mermaid
flowchart LR
    U["Business User Question"] --> C["Intent Classifier (Metric vs. RCA)"]
    C --> G["DuckDB SQL Generator (Gemini / Groq)"]
    G --> V["Read-Only SQL Guardrail & Execution"]
    V -->|SQL Error, Retry <= 3| G
    V -->|Success + RCA| D["Multi-Query Root-Cause Diagnostics"]
    V -->|Success + Metric| S["Executive Synthesis & Auto-Chart"]
    D --> S
    HF["Hugging Face Hub (LightGBM + SHAP Drivers)"] --> S
    S --> UI["Streamlit Dashboard + Plotly + CSV Export"]
```

## Key Engineering Highlights

- **Relational DuckDB Warehouse (`setup_db.py`)**: Consolidates 9 raw Olist CSVs into a compressed, sub-50 MB `ecommerce.duckdb` file with a pre-joined `vw_order_analytics` view.
- **Self-Correcting SQL Agent (`agent.py`)**: Enforces strict read-only SQL validation (blocks DDL/DML), automatically repairs DuckDB syntax/column errors across up to 3 iterations, and runs secondary diagnostic slices on "Why..." questions.
- **ML Root-Cause Modeling (`notebooks/olist_eda_modeling_pipeline.ipynb`)**: Benchmarks LightGBM, CatBoost, and XGBoost with 5-fold StratifiedKFold CV (leakage-free out-of-fold seller late-rate encoding) and exports SHAP feature attributions + serialized weights to Hugging Face Hub.
- **Zero-Bloat Deployment (`hf_loader.py` + `app.py`)**: Streams model weights directly from Hugging Face Hub at runtime so the GitHub repository stays fast and clean.

## Repository Structure

```text
olist-text2sql-rca-agent/
├── app.py                                   # Streamlit executive UI & risk simulator
├── agent.py                                 # LangGraph self-correcting Text-to-SQL & RCA engine
├── setup_db.py                              # DuckDB warehouse builder & verifier
├── hf_loader.py                             # Hugging Face Hub artifact loader
├── requirements.txt                         # Pinned production dependencies
├── notebooks/
│   └── olist_eda_modeling_pipeline.ipynb    # Full Kaggle EDA, preprocessing, ML & HF upload notebook
├── .streamlit/
│   ├── config.toml                          # UI theme
│   └── secrets.toml.example                 # Secrets template
└── data/                                    # Contains ecommerce.duckdb (<50 MB)
```

## Quickstart (Windows `cmd`)

```bat
git clone https://github.com/<your-username>/olist-text2sql-rca-agent.git
cd olist-text2sql-rca-agent
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python setup_db.py --raw-dir data\raw --db-path data\ecommerce.duckdb
streamlit run app.py
```

## License

MIT License. Dataset provided by Olist on Kaggle (`olistbr/brazilian-ecommerce`).
