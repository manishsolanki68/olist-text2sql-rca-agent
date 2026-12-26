"""Build and validate the local DuckDB analytical warehouse from Olist CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path
import duckdb


TABLE_FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def build_database(raw_dir: Path, db_path: Path, include_geolocation: bool = False) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        for table_name, filename in TABLE_FILES.items():
            if table_name == "geolocation" and not include_geolocation:
                continue
            csv_path = raw_dir / filename
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing required CSV: {csv_path}")

            con.execute(
                f"""
                CREATE TABLE {table_name} AS
                SELECT * FROM read_csv_auto('{csv_path.as_posix()}', header=TRUE, ignore_errors=TRUE);
                """
            )

        if include_geolocation and (raw_dir / TABLE_FILES["geolocation"]).exists():
            con.execute(
                """
                CREATE TABLE geolocation_zip AS
                SELECT
                    geolocation_zip_code_prefix AS zip_prefix,
                    AVG(geolocation_lat) AS lat,
                    AVG(geolocation_lng) AS lng,
                    ANY_VALUE(geolocation_city) AS city,
                    ANY_VALUE(geolocation_state) AS state
                FROM geolocation
                GROUP BY geolocation_zip_code_prefix;
                DROP TABLE geolocation;
                """
            )

        con.execute(
            """
            CREATE VIEW vw_order_analytics AS
            WITH item_agg AS (
                SELECT
                    oi.order_id,
                    COUNT(*) AS item_count,
                    SUM(oi.price) AS items_revenue,
                    SUM(oi.freight_value) AS freight_total,
                    SUM(oi.price + oi.freight_value) AS gross_order_value,
                    ANY_VALUE(oi.seller_id) AS primary_seller_id,
                    ANY_VALUE(COALESCE(ct.product_category_name_english, p.product_category_name, 'unknown')) AS primary_category
                FROM order_items oi
                LEFT JOIN products p ON oi.product_id = p.product_id
                LEFT JOIN category_translation ct ON p.product_category_name = ct.product_category_name
                GROUP BY oi.order_id
            ),
            pay_agg AS (
                SELECT
                    order_id,
                    SUM(payment_value) AS payment_total,
                    MAX(payment_installments) AS max_installments,
                    ANY_VALUE(payment_type) AS primary_payment_type
                FROM order_payments
                GROUP BY order_id
            ),
            rev_agg AS (
                SELECT
                    order_id,
                    AVG(review_score) AS avg_review_score,
                    COUNT(*) AS review_count
                FROM order_reviews
                GROUP BY order_id
            )
            SELECT
                o.order_id,
                o.customer_id,
                c.customer_unique_id,
                c.customer_city,
                c.customer_state,
                o.order_status,
                CAST(o.order_purchase_timestamp AS TIMESTAMP) AS order_purchase_ts,
                CAST(o.order_approved_at AS TIMESTAMP) AS order_approved_ts,
                CAST(o.order_delivered_carrier_date AS TIMESTAMP) AS order_carrier_ts,
                CAST(o.order_delivered_customer_date AS TIMESTAMP) AS order_delivered_ts,
                CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS order_estimated_ts,
                STRFTIME(CAST(o.order_purchase_timestamp AS TIMESTAMP), '%Y-%m') AS order_month,
                EXTRACT(YEAR FROM CAST(o.order_purchase_timestamp AS TIMESTAMP)) AS order_year,
                EXTRACT(QUARTER FROM CAST(o.order_purchase_timestamp AS TIMESTAMP)) AS order_quarter,
                DATEDIFF(
                    'day',
                    CAST(o.order_purchase_timestamp AS TIMESTAMP),
                    CAST(o.order_delivered_customer_date AS TIMESTAMP)
                ) AS actual_delivery_days,
                DATEDIFF(
                    'day',
                    CAST(o.order_estimated_delivery_date AS TIMESTAMP),
                    CAST(o.order_delivered_customer_date AS TIMESTAMP)
                ) AS delivery_delay_days,
                CASE
                    WHEN o.order_delivered_customer_date IS NOT NULL
                         AND CAST(o.order_delivered_customer_date AS TIMESTAMP) > CAST(o.order_estimated_delivery_date AS TIMESTAMP)
                    THEN 1 ELSE 0
                END AS is_late_delivery,
                ia.item_count,
                ia.items_revenue,
                ia.freight_total,
                ia.gross_order_value,
                ia.primary_seller_id,
                s.seller_state,
                ia.primary_category,
                pa.payment_total,
                pa.max_installments,
                pa.primary_payment_type,
                ra.avg_review_score
            FROM orders o
            LEFT JOIN customers c ON o.customer_id = c.customer_id
            LEFT JOIN item_agg ia ON o.order_id = ia.order_id
            LEFT JOIN sellers s ON ia.primary_seller_id = s.seller_id
            LEFT JOIN pay_agg pa ON o.order_id = pa.order_id
            LEFT JOIN rev_agg ra ON o.order_id = ra.order_id;
            """
        )

        con.execute("CHECKPOINT;")
        print(f"Database built at {db_path} ({db_path.stat().st_size / (1024 * 1024):.2f} MB)")

        tables = con.execute("SHOW TABLES;").fetchall()
        print("\nLoaded tables & views:")
        for (tbl,) in tables:
            count = con.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0]
            print(f"  - {tbl:<24} {count:>10,} rows")

        sample = con.execute(
            """
            SELECT
                order_month,
                COUNT(*) AS orders,
                ROUND(SUM(gross_order_value), 2) AS gmv_brl,
                ROUND(AVG(is_late_delivery) * 100, 2) AS late_rate_pct,
                ROUND(AVG(avg_review_score), 2) AS avg_review
            FROM vw_order_analytics
            WHERE order_status = 'delivered'
            GROUP BY order_month
            ORDER BY order_month DESC
            LIMIT 5;
            """
        ).fetchdf()
        print("\nVerification query (latest 5 delivered months):")
        print(sample.to_string(index=False))
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Olist DuckDB warehouse.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--db-path", type=Path, default=Path("data/ecommerce.duckdb"))
    parser.add_argument("--include-geolocation", action="store_true")
    args = parser.parse_args()
    build_database(args.raw_dir, args.db_path, args.include_geolocation)


if __name__ == "__main__":
    main()
