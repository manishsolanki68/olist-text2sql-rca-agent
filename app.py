"""Streamlit interface for the Enterprise Text-to-SQL & Root-Cause Analysis Agent."""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from agent import build_sql_rca_agent
from hf_loader import ensure_duckdb_available, load_hf_artifacts

load_dotenv()

st.set_page_config(
    page_title="Olist Enterprise Text-to-SQL & RCA Agent",
    page_icon="📊",
    layout="wide",
)


def get_secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


@st.cache_resource
def load_resources(hf_repo: str):
    hf_token = get_secret("HF_TOKEN")
    db_path = ensure_duckdb_available(
        local_db_path=Path("data/ecommerce.duckdb"),
        repo_id=hf_repo or None,
        hf_token=hf_token or None,
    )
    ml_bundle = load_hf_artifacts(repo_id=hf_repo or None, hf_token=hf_token or None)
    return db_path, ml_bundle


@st.cache_data(ttl=3600)
def load_kpi_snapshot(db_path_str: str) -> dict[str, float]:
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        row = con.execute(
            """
            SELECT
                COUNT(*) AS total_orders,
                ROUND(SUM(gross_order_value), 2) AS total_gmv,
                ROUND(AVG(is_late_delivery) * 100, 2) AS late_rate_pct,
                ROUND(AVG(avg_review_score), 2) AS avg_review
            FROM vw_order_analytics
            WHERE order_status = 'delivered';
            """
        ).fetchone()
        return {
            "total_orders": row[0] or 0,
            "total_gmv": row[1] or 0.0,
            "late_rate_pct": row[2] or 0.0,
            "avg_review": row[3] or 0.0,
        }
    finally:
        con.close()


def render_chart(df: pd.DataFrame, chart_spec: dict) -> None:
    if df.empty or not chart_spec:
        return
    ctype = chart_spec.get("chart_type", "none")
    x_col = chart_spec.get("x")
    y_col = chart_spec.get("y")
    title = chart_spec.get("title", "Query Visualization")

    if ctype == "none" or x_col not in df.columns or y_col not in df.columns:
        return

    if ctype == "line":
        fig = px.line(df, x=x_col, y=y_col, markers=True, title=title)
    elif ctype == "bar":
        fig = px.bar(df, x=x_col, y=y_col, title=title)
    elif ctype == "scatter":
        fig = px.scatter(df, x=x_col, y=y_col, title=title)
    else:
        return

    fig.update_layout(margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig, use_container_width=True)


with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("LLM Provider", ["gemini", "groq"], index=0)
    default_model = "gemini-3.5-flash-lite" if provider == "gemini" else "llama-3.3-70b-versatile"
    model_name = st.text_input("Model Name", value=default_model)

    secret_key_name = "GOOGLE_API_KEY" if provider == "gemini" else "GROQ_API_KEY"
    stored_key = get_secret(secret_key_name)
    api_key = st.text_input(
        f"{provider.title()} API Key",
        value=stored_key,
        type="password",
        help="Loaded automatically from Streamlit Secrets when deployed.",
    )
    hf_repo = st.text_input(
        "Hugging Face Repo ID (optional)",
        value=get_secret("HF_REPO_ID"),
        placeholder="username/olist-rca-models",
    )

    st.divider()
    st.caption("Sample Executive Prompts")
    sample_prompts = [
        "Why did customer review scores drop for late deliveries across states?",
        "What are the top 10 product categories by delivered GMV and their late delivery rates?",
        "Show monthly delivered revenue and order volume from 2017 to 2018.",
        "Why did revenue dip in August 2018 compared to July 2018?",
    ]
    for idx, prompt_text in enumerate(sample_prompts):
        if st.button(prompt_text, key=f"sample_{idx}", use_container_width=True):
            st.session_state["active_question"] = prompt_text


st.title("Enterprise Text-to-SQL & Root-Cause Analysis Agent")
st.caption("Powered by DuckDB, LangGraph Self-Correcting SQL, and Hugging Face LightGBM Risk Weights")

try:
    db_path, ml_bundle = load_resources(hf_repo)
    kpis = load_kpi_snapshot(str(db_path))
except Exception as exc:
    st.error(f"Initialization failed: {exc}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Delivered Orders", f"{kpis['total_orders']:,}")
c2.metric("Delivered GMV (BRL)", f"R$ {kpis['total_gmv']:,.0f}")
c3.metric("Late Delivery Rate", f"{kpis['late_rate_pct']:.2f}%")
c4.metric("Avg Review Score", f"{kpis['avg_review']:.2f} / 5.0")

tab_agent, tab_ml = st.tabs(["SQL & Root-Cause Agent", "Late-Delivery Risk Simulator (HF Model)"])

with tab_agent:
    question = st.text_input(
        "Ask a business question about Olist E-Commerce:",
        value=st.session_state.get("active_question", ""),
        placeholder="e.g., Why are review scores lowest in Rio de Janeiro?",
    )
    run_btn = st.button("Run Analysis", type="primary")

    if run_btn and question.strip():
        if not api_key:
            st.warning(f"Please enter your {provider.title()} API key in the sidebar or Streamlit Secrets.")
        else:
            with st.spinner("Running LangGraph SQL & Root-Cause pipeline..."):
                compiled = build_sql_rca_agent(
                    db_path=db_path,
                    provider=provider,
                    api_key=api_key,
                    model_name=model_name,
                    model_metadata=ml_bundle.get("metadata"),
                )
                result = compiled.invoke({"question": question.strip(), "max_attempts": 3})

            st.subheader("Executive Summary")
            st.markdown(result.get("executive_summary", "No summary produced."))

            records = result.get("result_records", [])
            df_res = pd.DataFrame(records)
            if not df_res.empty:
                render_chart(df_res, result.get("chart_spec", {}))
                st.subheader("Query Result Data")
                st.dataframe(df_res, use_container_width=True)
                st.download_button(
                    "Download Result CSV",
                    data=df_res.to_csv(index=False).encode("utf-8"),
                    file_name="query_result.csv",
                    mime="text/csv",
                )

            with st.expander("Generated DuckDB SQL & Agent Trace"):
                st.code(result.get("sql_query", ""), language="sql")
                if result.get("rca_queries"):
                    st.markdown("**Root-Cause Diagnostic Queries Executed:**")
                    for diag in result["rca_queries"]:
                        st.markdown(f"- *{diag['title']}*")
                        st.code(diag["sql"], language="sql")
                st.markdown("**Execution Trace:**")
                for step in result.get("trace", []):
                    st.write(f"- {step}")

with tab_ml:
    st.subheader("Order Late-Delivery Risk Predictor")
    model = ml_bundle.get("model")
    metadata = ml_bundle.get("metadata")

    if model is None or metadata is None:
        st.info(
            "No trained LightGBM model loaded yet. Run the Kaggle notebook, upload "
            "`late_delivery_lgbm.joblib` and `model_metadata.json` to Hugging Face Hub, "
            "and set `HF_REPO_ID` in the sidebar or Streamlit Secrets."
        )
    else:
        st.caption(
            f"Loaded from `{ml_bundle['source']}` | Validation ROC-AUC: "
            f"**{metadata.get('cv_roc_auc', 0):.4f}** | PR-AUC: **{metadata.get('cv_pr_auc', 0):.4f}**"
        )
        col_a, col_b, col_c = st.columns(3)
        price = col_a.number_input("Item Price (BRL)", min_value=5.0, max_value=5000.0, value=149.9)
        freight = col_b.number_input("Freight Cost (BRL)", min_value=0.0, max_value=500.0, value=28.5)
        est_days = col_c.slider("Promised Delivery Window (Days)", 3, 60, 18)

        col_d, col_e, col_f = st.columns(3)
        weight_g = col_d.number_input("Product Weight (g)", min_value=50, max_value=30000, value=1200)
        same_state = col_e.selectbox("Same State (Seller == Customer)?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        purchase_month = col_f.slider("Purchase Month", 1, 12, 11)

        if st.button("Predict Late-Delivery Probability", type="primary"):
            feature_order = metadata["feature_columns"]
            sample_row = {
                "items_revenue": price,
                "freight_total": freight,
                "freight_ratio": freight / max(price, 1.0),
                "item_count": 1,
                "promised_days": est_days,
                "product_weight_g": weight_g,
                "product_volume_cm3": 4500.0,
                "same_state": same_state,
                "purchase_month": purchase_month,
                "purchase_dayofweek": 2,
                "seller_hist_late_rate": metadata.get("global_late_rate", 0.08),
            }
            X_input = pd.DataFrame([[sample_row.get(col, 0.0) for col in feature_order]], columns=feature_order)
            prob = float(model.predict_proba(X_input)[0, 1])

            st.metric("Predicted Late-Delivery Risk", f"{prob * 100:.1f}%")
            if prob >= 0.25:
                st.error("High late-delivery risk — consider carrier escalation or proactive customer ETA update.")
            elif prob >= 0.12:
                st.warning("Moderate late-delivery risk — monitor dispatch SLA closely.")
            else:
                st.success("Low late-delivery risk — within standard SLA expectations.")

        if metadata.get("top_shap_drivers"):
            st.markdown("**Global Top Root-Cause Drivers (SHAP Mean |Impact|):**")
            st.dataframe(pd.DataFrame(metadata["top_shap_drivers"]), use_container_width=True)
