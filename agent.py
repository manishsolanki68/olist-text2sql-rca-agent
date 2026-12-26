"""Self-correcting LangGraph Text-to-SQL and Root-Cause Analysis agent for DuckDB."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

import duckdb
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph


FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL)\b",
    re.IGNORECASE,
)

BUSINESS_GLOSSARY = """
Database Engine: DuckDB (PostgreSQL-compatible SQL dialect).
Primary Analytical View (PREFER THIS VIEW for most revenue, order, delivery, category, state, payment, and review queries):
- vw_order_analytics(
    order_id, customer_id, customer_unique_id, customer_city, customer_state,
    order_status, order_purchase_ts, order_approved_ts, order_carrier_ts,
    order_delivered_ts, order_estimated_ts, order_month, order_year, order_quarter,
    actual_delivery_days, delivery_delay_days, is_late_delivery,
    item_count, items_revenue, freight_total, gross_order_value,
    primary_seller_id, seller_state, primary_category,
    payment_total, max_installments, primary_payment_type, avg_review_score
  )

Base Relational Tables (available for granular item/product/seller/review text joins):
- orders, order_items, order_payments, order_reviews, products, customers, sellers, category_translation.

Business Definitions:
- GMV / Revenue: SUM(gross_order_value) or SUM(items_revenue) where order_status = 'delivered'.
- Late Delivery Rate: AVG(is_late_delivery) * 100.0 (is_late_delivery = 1 when delivered after estimated date).
- Delivery Delay (Days): delivery_delay_days (positive = late, negative = early).
- Dataset Time Span: September 2016 to October 2018 (peak complete months: 2017-01 to 2018-08).
- Currency: Brazilian Real (BRL).
"""


class AgentState(TypedDict, total=False):
    question: str
    intent: Literal["metric_lookup", "root_cause"]
    schema_context: str
    sql_query: str
    sql_error: str
    attempts: int
    max_attempts: int
    result_records: list[dict[str, Any]]
    result_columns: list[str]
    row_count: int
    rca_queries: list[dict[str, Any]]
    chart_spec: dict[str, Any]
    executive_summary: str
    trace: list[str]


def extract_text_content(content: Any) -> str:
    """Extract plain text from string or list-of-dict LangChain/Gemini responses."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if "text" in block and isinstance(block["text"], str):
                    parts.append(block["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def get_llm(provider: str = "gemini", api_key: str | None = None, model_name: str | None = None):
    provider = provider.lower().strip()
    if provider == "groq":
        from langchain_groq import ChatGroq

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing GROQ_API_KEY.")
        return ChatGroq(
            api_key=key,
            model=model_name or "llama-3.3-70b-versatile",
            temperature=0.0,
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Missing GOOGLE_API_KEY / GEMINI_API_KEY.")
    return ChatGoogleGenerativeAI(
        google_api_key=key,
        model=model_name or "gemini-3.5-flash-lite",
        temperature=0.0,
    )


def inspect_schema(db_path: Path) -> str:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = con.execute("SHOW TABLES;").fetchall()
        lines = [BUSINESS_GLOSSARY.strip(), "", "Live Table Columns:"]
        for (tbl,) in tables:
            cols = con.execute(f"DESCRIBE {tbl};").fetchall()
            col_sig = ", ".join(f"{c[0]}:{c[1]}" for c in cols[:30])
            lines.append(f"- {tbl}({col_sig})")
        return "\n".join(lines)
    finally:
        con.close()


def sanitize_and_validate_sql(raw_sql: str, default_limit: int = 200) -> str:
    sql = raw_sql.strip()
    sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\s*```$", "", sql).strip()
    sql = sql.rstrip(";").strip()

    if not re.match(r"^(SELECT|WITH)\b", sql, flags=re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    if FORBIDDEN_SQL_PATTERN.search(sql):
        raise ValueError("Query contains forbidden write or administrative SQL keywords.")
    if ";" in sql:
        raise ValueError("Multiple SQL statements are not permitted.")

    if not re.search(r"\bLIMIT\s+\d+\b", sql, flags=re.IGNORECASE):
        sql = f"{sql} LIMIT {default_limit}"
    return sql


def run_readonly_sql(db_path: Path, sql: str) -> pd.DataFrame:
    safe_sql = sanitize_and_validate_sql(sql)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(safe_sql).fetchdf()
    finally:
        con.close()


def extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
        return {}


def build_sql_rca_agent(
    db_path: Path,
    provider: str = "gemini",
    api_key: str | None = None,
    model_name: str | None = None,
    model_metadata: dict[str, Any] | None = None,
):
    llm = get_llm(provider=provider, api_key=api_key, model_name=model_name)
    schema_str = inspect_schema(db_path)

    def classify_intent(state: AgentState) -> AgentState:
        question = state["question"]
        prompt = (
            "Classify the business analytics question as either 'root_cause' "
            "(asks why something changed, dropped, spiked, underperformed, or requests drivers/diagnosis) "
            "or 'metric_lookup' (asks for a direct table, trend, ranking, or KPI). "
            "Respond with strictly one word: root_cause or metric_lookup."
        )
        resp = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=question)])
        text = extract_text_content(resp.content).lower()
        label = "root_cause" if "root_cause" in text else "metric_lookup"
        trace = list(state.get("trace", []))
        trace.append(f"Intent classified as: {label}")
        return {
            **state,
            "intent": label,
            "schema_context": schema_str,
            "attempts": 0,
            "max_attempts": state.get("max_attempts", 3),
            "trace": trace,
        }

    def generate_sql(state: AgentState) -> AgentState:
        attempts = state.get("attempts", 0) + 1
        prev_error = state.get("sql_error", "")
        prev_sql = state.get("sql_query", "")

        sys_prompt = (
            "You are a principal analytics engineer writing DuckDB SQL for Olist Brazilian E-Commerce. "
            "Return ONLY a single valid DuckDB SELECT/WITH query with no markdown fences and no explanation. "
            "Prefer vw_order_analytics when columns exist. Always round floats to 2 decimals and order meaningfully."
        )
        user_msg = f"Schema:\n{state['schema_context']}\n\nUser Question: {state['question']}"
        if prev_error:
            user_msg += (
                f"\n\nPrevious SQL failed:\n{prev_sql}\n"
                f"DuckDB Error: {prev_error}\n"
                "Fix the SQL error and return only the corrected DuckDB query."
            )

        resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)])
        raw_sql = extract_text_content(resp.content)
        trace = list(state.get("trace", []))
        trace.append(f"SQL generation attempt {attempts}")
        return {**state, "sql_query": raw_sql, "attempts": attempts, "trace": trace}

    def execute_sql(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        try:
            safe_sql = sanitize_and_validate_sql(state["sql_query"])
            df = run_readonly_sql(db_path, safe_sql)
            records = json.loads(df.head(100).to_json(orient="records", date_format="iso"))
            trace.append(f"SQL succeeded ({len(df)} rows returned)")
            return {
                **state,
                "sql_query": safe_sql,
                "sql_error": "",
                "result_records": records,
                "result_columns": list(df.columns),
                "row_count": len(df),
                "trace": trace,
            }
        except Exception as exc:
            trace.append(f"SQL error: {exc}")
            return {**state, "sql_error": str(exc), "trace": trace}

    def route_after_execute(state: AgentState) -> str:
        if state.get("sql_error"):
            if state.get("attempts", 0) < state.get("max_attempts", 3):
                return "generate_sql"
            return "synthesize"
        if state.get("intent") == "root_cause":
            return "run_rca_diagnostics"
        return "synthesize"

    def run_rca_diagnostics(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        sys_prompt = (
            "You are performing Root-Cause Analysis on Olist E-Commerce in DuckDB. "
            "Given the user question and primary query result, propose 2 focused diagnostic SQL queries "
            "(for example: breakdown by primary_category, customer_state, is_late_delivery, or freight/order volume). "
            'Return strict JSON: {"diagnostics": [{"title": "...", "sql": "SELECT ..."}, ...]}'
        )
        user_msg = (
            f"Schema:\n{state['schema_context']}\n\n"
            f"Question: {state['question']}\n"
            f"Primary Result Sample: {json.dumps(state.get('result_records', [])[:15])}"
        )
        resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)])
        payload = extract_json_block(extract_text_content(resp.content))
        diagnostics = payload.get("diagnostics", [])[:2]

        rca_outputs: list[dict[str, Any]] = []
        for item in diagnostics:
            title = item.get("title", "Diagnostic Slice")
            sql = item.get("sql", "")
            try:
                safe_sql = sanitize_and_validate_sql(sql, default_limit=25)
                df = run_readonly_sql(db_path, safe_sql)
                rca_outputs.append(
                    {
                        "title": title,
                        "sql": safe_sql,
                        "records": json.loads(df.head(20).to_json(orient="records", date_format="iso")),
                    }
                )
                trace.append(f"RCA diagnostic '{title}' succeeded ({len(df)} rows)")
            except Exception as exc:
                trace.append(f"RCA diagnostic '{title}' skipped: {exc}")

        return {**state, "rca_queries": rca_outputs, "trace": trace}

    def synthesize(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        if state.get("sql_error"):
            return {
                **state,
                "executive_summary": (
                    f"The SQL agent could not execute a valid query after {state.get('attempts', 0)} attempts. "
                    f"Last error: {state['sql_error']}"
                ),
                "chart_spec": {"chart_type": "none"},
                "trace": trace,
            }

        ml_context = ""
        if model_metadata and model_metadata.get("top_shap_drivers"):
            ml_context = (
                "\nPre-trained LightGBM Late-Delivery Model Top SHAP Drivers: "
                + json.dumps(model_metadata["top_shap_drivers"][:5])
            )

        sys_prompt = (
            "You are a senior business intelligence analyst presenting findings to executives. "
            "Using ONLY the verified SQL results below, return strict JSON with two keys:\n"
            '1. "executive_summary": Concise, quantitative markdown summary (3-5 bullets, exact numbers, '
            "root causes and concrete business recommendations if applicable).\n"
            '2. "chart_spec": {"chart_type": "bar"|"line"|"scatter"|"none", "x": "<col>", "y": "<col>", "title": "<title>"}'
        )
        user_msg = (
            f"Question: {state['question']}\n"
            f"Primary SQL: {state['sql_query']}\n"
            f"Columns: {state.get('result_columns', [])}\n"
            f"Primary Result ({state.get('row_count', 0)} rows, top 25 shown): "
            f"{json.dumps(state.get('result_records', [])[:25])}\n"
            f"RCA Diagnostics: {json.dumps(state.get('rca_queries', []))}"
            f"{ml_context}"
        )
        resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)])
        raw_text = extract_text_content(resp.content)
        parsed = extract_json_block(raw_text)
        summary = parsed.get("executive_summary") or raw_text
        chart_spec = parsed.get("chart_spec") or {"chart_type": "none"}
        trace.append("Executive synthesis complete")
        return {
            **state,
            "executive_summary": summary,
            "chart_spec": chart_spec,
            "trace": trace,
        }

    graph = StateGraph(AgentState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("generate_sql", generate_sql)
    graph.add_node("execute_sql", execute_sql)
    graph.add_node("run_rca_diagnostics", run_rca_diagnostics)
    graph.add_node("synthesize", synthesize)

    graph.set_entry_point("classify_intent")
    graph.add_edge("classify_intent", "generate_sql")
    graph.add_edge("generate_sql", "execute_sql")
    graph.add_conditional_edges(
        "execute_sql",
        route_after_execute,
        {
            "generate_sql": "generate_sql",
            "run_rca_diagnostics": "run_rca_diagnostics",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("run_rca_diagnostics", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()