"""
TPC-DS Benchmark Queries for ClickHouse Load Testing

This module contains a subset of TPC-DS queries adapted for ClickHouse.
TPC-DS is a decision support benchmark that represents complex business intelligence workloads.
"""

# TPC-DS Query Templates (adapted for ClickHouse)
# These are simplified versions - in production you'd use the full 99 query set

TPCDS_QUERIES = {
    "query1": {
        "name": "Customer Returns Analysis",
        "description": "Analyze customer returns with store returns",
        "sql": """
        SELECT
            c_customer_id,
            c_first_name,
            c_last_name,
            sum(sr_return_amt) as total_returns
        FROM store_returns
        JOIN customer ON sr_customer_sk = c_customer_sk
        WHERE sr_return_amt > 1000
        GROUP BY c_customer_id, c_first_name, c_last_name
        ORDER BY total_returns DESC
        LIMIT 100
        """,
        "complexity": "medium"
    },

    "query2": {
        "name": "Weekly Sales Analysis",
        "description": "Analyze weekly web sales by date",
        "sql": """
        SELECT
            d_week_seq,
            sum(ws_ext_sales_price) as weekly_sales,
            count(distinct ws_order_number) as order_count
        FROM web_sales
        JOIN date_dim ON ws_sold_date_sk = d_date_sk
        WHERE d_year = 2020
        GROUP BY d_week_seq
        ORDER BY d_week_seq
        """,
        "complexity": "low"
    },

    "query3": {
        "name": "Item Sales by Brand",
        "description": "Top selling items by brand and manufacturer",
        "sql": """
        SELECT
            i_brand,
            i_manufact,
            sum(ss_sales_price) as total_sales,
            count(*) as sales_count
        FROM store_sales
        JOIN item ON ss_item_sk = i_item_sk
        WHERE i_category = 'Electronics'
        GROUP BY i_brand, i_manufact
        HAVING total_sales > 10000
        ORDER BY total_sales DESC
        LIMIT 50
        """,
        "complexity": "medium"
    },

    "query4": {
        "name": "Customer Demographics Analysis",
        "description": "Analyze customer purchase patterns by demographics",
        "sql": """
        SELECT
            cd_gender,
            cd_marital_status,
            cd_education_status,
            count(distinct c_customer_sk) as customer_count,
            avg(ss_sales_price) as avg_purchase
        FROM customer
        JOIN customer_demographics ON c_current_cdemo_sk = cd_demo_sk
        LEFT JOIN store_sales ON c_customer_sk = ss_customer_sk
        GROUP BY cd_gender, cd_marital_status, cd_education_status
        ORDER BY customer_count DESC
        """,
        "complexity": "medium"
    },

    "query5": {
        "name": "Store Performance Analysis",
        "description": "Analyze store performance metrics",
        "sql": """
        SELECT
            s_store_name,
            s_state,
            sum(ss_net_profit) as total_profit,
            sum(ss_sales_price) as total_sales,
            count(distinct ss_ticket_number) as transaction_count
        FROM store_sales
        JOIN store ON ss_store_sk = s_store_sk
        JOIN date_dim ON ss_sold_date_sk = d_date_sk
        WHERE d_year = 2020 AND d_moy = 12
        GROUP BY s_store_name, s_state
        ORDER BY total_profit DESC
        """,
        "complexity": "high"
    },

    "query6": {
        "name": "Catalog Sales Analysis",
        "description": "Analyze catalog sales with customer and item details",
        "sql": """
        SELECT
            i_item_id,
            i_item_desc,
            c_customer_id,
            sum(cs_quantity) as total_quantity,
            sum(cs_sales_price) as total_sales
        FROM catalog_sales
        JOIN item ON cs_item_sk = i_item_sk
        JOIN customer ON cs_bill_customer_sk = c_customer_sk
        GROUP BY i_item_id, i_item_desc, c_customer_id
        HAVING total_sales > 500
        ORDER BY total_sales DESC
        LIMIT 100
        """,
        "complexity": "medium"
    },

    "query7": {
        "name": "Promotion Effectiveness",
        "description": "Analyze promotion effectiveness on store sales",
        "sql": """
        SELECT
            p_promo_name,
            sum(ss_sales_price) as promo_sales,
            count(distinct ss_customer_sk) as unique_customers,
            avg(ss_quantity) as avg_quantity
        FROM store_sales
        JOIN promotion ON ss_promo_sk = p_promo_sk
        WHERE p_start_date_sk >= 2451545
        GROUP BY p_promo_name
        ORDER BY promo_sales DESC
        """,
        "complexity": "low"
    },

    "query8": {
        "name": "Cross-Channel Sales Comparison",
        "description": "Compare sales across different channels",
        "sql": """
        SELECT
            'Store' as channel,
            count(distinct ss_ticket_number) as transactions,
            sum(ss_sales_price) as total_sales
        FROM store_sales
        UNION ALL
        SELECT
            'Web' as channel,
            count(distinct ws_order_number) as transactions,
            sum(ws_sales_price) as total_sales
        FROM web_sales
        UNION ALL
        SELECT
            'Catalog' as channel,
            count(distinct cs_order_number) as transactions,
            sum(cs_sales_price) as total_sales
        FROM catalog_sales
        """,
        "complexity": "high"
    },

    "query9": {
        "name": "Time-based Sales Patterns",
        "description": "Analyze sales patterns by time of day",
        "sql": """
        SELECT
            t_hour,
            t_am_pm,
            count(*) as transaction_count,
            sum(ss_sales_price) as hourly_sales,
            avg(ss_sales_price) as avg_transaction
        FROM store_sales
        JOIN time_dim ON ss_sold_time_sk = t_time_sk
        GROUP BY t_hour, t_am_pm
        ORDER BY t_hour
        """,
        "complexity": "low"
    },

    "query10": {
        "name": "Customer Lifetime Value",
        "description": "Calculate customer lifetime value with multi-channel purchases",
        "sql": """
        WITH customer_purchases AS (
            SELECT c_customer_sk, sum(ss_sales_price) as store_sales
            FROM store_sales
            JOIN customer ON ss_customer_sk = c_customer_sk
            GROUP BY c_customer_sk
        ),
        customer_web AS (
            SELECT c_customer_sk, sum(ws_sales_price) as web_sales
            FROM web_sales
            JOIN customer ON ws_bill_customer_sk = c_customer_sk
            GROUP BY c_customer_sk
        )
        SELECT
            c.c_customer_id,
            coalesce(cp.store_sales, 0) + coalesce(cw.web_sales, 0) as lifetime_value
        FROM customer c
        LEFT JOIN customer_purchases cp ON c.c_customer_sk = cp.c_customer_sk
        LEFT JOIN customer_web cw ON c.c_customer_sk = cw.c_customer_sk
        WHERE lifetime_value > 1000
        ORDER BY lifetime_value DESC
        LIMIT 100
        """,
        "complexity": "high"
    },

    # Additional simple aggregation queries for varying load
    "query11": {
        "name": "Simple Count Query",
        "description": "Simple count for baseline testing",
        "sql": "SELECT count(*) as total_rows FROM store_sales",
        "complexity": "low"
    },

    "query12": {
        "name": "Date Range Aggregation",
        "description": "Aggregate sales over date range",
        "sql": """
        SELECT
            d_year,
            d_moy,
            sum(ss_sales_price) as monthly_sales
        FROM store_sales
        JOIN date_dim ON ss_sold_date_sk = d_date_sk
        GROUP BY d_year, d_moy
        ORDER BY d_year, d_moy
        """,
        "complexity": "low"
    }
}


def get_query(query_id):
    """Get a specific TPC-DS query by ID"""
    return TPCDS_QUERIES.get(query_id)


def get_all_queries():
    """Get all TPC-DS queries"""
    return TPCDS_QUERIES


def get_queries_by_complexity(complexity):
    """Get queries filtered by complexity level"""
    return {
        qid: query for qid, query in TPCDS_QUERIES.items()
        if query["complexity"] == complexity
    }


def list_query_ids():
    """List all available query IDs"""
    return list(TPCDS_QUERIES.keys())
