# ClickHouse Load Testing Tool with TPC-DS Benchmark

A comprehensive load testing solution for ClickHouse databases using the TPC-DS benchmark. Features include multi-threaded query execution, real-time metrics collection, and an interactive Streamlit UI for controlling tests and visualizing results.

## Features

- **TPC-DS Benchmark Queries**: Industry-standard decision support benchmark queries
- **Concurrent Execution**: Multi-threaded load testing with configurable concurrency
- **Real-time Metrics**: Comprehensive performance metrics including latency percentiles, QPS, and success rates
- **Interactive UI**: Streamlit-based web interface for easy test configuration and result visualization
- **Detailed Analytics**: Per-query statistics, execution timelines, and distribution charts
- **Export Capability**: Export results to JSON for further analysis

## Components

### 1. `clickhouse_tpcds_queries.py`
Contains 12 TPC-DS benchmark queries adapted for ClickHouse, ranging from simple aggregations to complex multi-table joins. Queries are categorized by complexity (low, medium, high).

**Key Functions:**
- `get_query(query_id)`: Get a specific query by ID
- `get_all_queries()`: Get all available queries
- `get_queries_by_complexity(complexity)`: Filter queries by complexity level

### 2. `clickhouse_loadtest.py`
Core load testing engine that executes queries against ClickHouse and collects metrics.

**Key Classes:**
- `ClickHouseLoadTester`: Main load testing class
  - `test_connection()`: Verify ClickHouse connectivity
  - `execute_query()`: Execute a single query and collect metrics
  - `run_load_test()`: Run a full load test with specified parameters
  - `calculate_metrics()`: Calculate aggregate statistics
  - `export_results()`: Export results to JSON

**Metrics Collected:**
- Total/successful/failed queries
- Min/max/average/median query duration
- P50, P95, P99 latency percentiles
- Queries per second (QPS)
- Total rows returned

### 3. `streamlit_loadtest_ui.py`
Interactive Streamlit web application for controlling load tests and visualizing results.

**Features:**
- Connection configuration and testing
- Load test parameter configuration
- Query selection (all, by complexity, or custom)
- Real-time test execution
- Interactive visualizations (histograms, timelines, bar charts)
- Results export to JSON

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

Required packages:
- `clickhouse-connect`: ClickHouse Python client
- `streamlit`: Web UI framework
- `pandas`: Data manipulation
- `plotly`: Interactive visualizations

## Usage

### Option 1: Streamlit UI (Recommended)

1. **Launch the Streamlit application:**
```bash
streamlit run streamlit_loadtest_ui.py
```

2. **Configure connection:**
   - Enter your ClickHouse host, port, username, password, and database
   - Click "Test Connection" to verify connectivity

3. **Configure load test:**
   - Select number of iterations (how many times to run each query)
   - Set concurrent threads (parallel execution)
   - Choose delay between queries (optional)
   - Select queries (all, by complexity, or custom selection)

4. **Run the test:**
   - Click "Run Load Test"
   - Monitor progress in real-time
   - View results and metrics

5. **Export results:**
   - Click "Export Results" to download JSON file with all metrics

### Option 2: Python Script

```python
from clickhouse_loadtest import ClickHouseLoadTester

# Initialize tester
tester = ClickHouseLoadTester(
    host="your-clickhouse-host.cloud",
    port=8443,
    username="default",
    password="your-password",
    database="default",
    secure=True  # Use HTTPS
)

# Test connection
success, message = tester.test_connection()
print(f"Connection: {message}")

# Run load test
results = tester.run_load_test(
    query_ids=["query1", "query2", "query3"],  # Specific queries
    num_iterations=10,  # Run each query 10 times
    num_threads=4,      # 4 concurrent threads
    delay_between_queries=0.0  # No delay
)

# Get metrics
metrics = tester.calculate_metrics(results)
print(f"Total Queries: {metrics.total_queries}")
print(f"Avg Query Time: {metrics.avg_query_time:.3f}s")
print(f"P95 Latency: {metrics.p95_query_time:.3f}s")
print(f"QPS: {metrics.queries_per_second:.2f}")

# Export results
tester.export_results("results.json")
```

## ClickHouse Schema Requirements

The TPC-DS queries expect a TPC-DS schema in ClickHouse. You need the following tables:

- `store_sales`
- `web_sales`
- `catalog_sales`
- `store_returns`
- `customer`
- `customer_demographics`
- `item`
- `store`
- `date_dim`
- `time_dim`
- `promotion`

### Setting up TPC-DS Schema

You can generate TPC-DS data using the official TPC-DS data generator:

1. **Download TPC-DS tools:**
```bash
git clone https://github.com/databricks/tpcds-kit.git
cd tpcds-kit/tools
make
```

2. **Generate data:**
```bash
# Generate 1GB of data (scale factor 1)
./dsdgen -scale 1 -dir /path/to/output
```

3. **Create tables in ClickHouse:**
```sql
-- Example: store_sales table
CREATE TABLE store_sales
(
    ss_sold_date_sk Int32,
    ss_sold_time_sk Int32,
    ss_item_sk Int32,
    ss_customer_sk Int32,
    ss_cdemo_sk Int32,
    ss_hdemo_sk Int32,
    ss_addr_sk Int32,
    ss_store_sk Int32,
    ss_promo_sk Int32,
    ss_ticket_number Int32,
    ss_quantity Int32,
    ss_wholesale_cost Decimal(7,2),
    ss_list_price Decimal(7,2),
    ss_sales_price Decimal(7,2),
    ss_ext_discount_amt Decimal(7,2),
    ss_ext_sales_price Decimal(7,2),
    ss_ext_wholesale_cost Decimal(7,2),
    ss_ext_list_price Decimal(7,2),
    ss_ext_tax Decimal(7,2),
    ss_coupon_amt Decimal(7,2),
    ss_net_paid Decimal(7,2),
    ss_net_paid_inc_tax Decimal(7,2),
    ss_net_profit Decimal(7,2)
)
ENGINE = MergeTree()
ORDER BY (ss_sold_date_sk, ss_sold_time_sk, ss_item_sk);

-- Repeat for other tables...
```

4. **Load data:**
```bash
# Use clickhouse-client to load CSV files
clickhouse-client --query="INSERT INTO store_sales FORMAT CSV" < store_sales.dat
```

## Metrics Explained

| Metric | Description |
|--------|-------------|
| **Total Queries** | Total number of queries executed |
| **Success Rate** | Percentage of queries that completed successfully |
| **Avg Query Time** | Average execution time across all successful queries |
| **P50 Latency** | 50th percentile (median) query execution time |
| **P95 Latency** | 95th percentile query execution time |
| **P99 Latency** | 99th percentile query execution time |
| **QPS** | Queries Per Second - throughput metric |
| **Total Rows Returned** | Sum of rows returned by all queries |

## TPC-DS Queries

The tool includes 12 TPC-DS queries covering various analytical workloads:

| Query ID | Name | Complexity | Description |
|----------|------|------------|-------------|
| query1 | Customer Returns Analysis | Medium | Analyze customer returns with store returns |
| query2 | Weekly Sales Analysis | Low | Analyze weekly web sales by date |
| query3 | Item Sales by Brand | Medium | Top selling items by brand and manufacturer |
| query4 | Customer Demographics | Medium | Analyze customer purchase patterns |
| query5 | Store Performance | High | Analyze store performance metrics |
| query6 | Catalog Sales | Medium | Analyze catalog sales with details |
| query7 | Promotion Effectiveness | Low | Analyze promotion effectiveness |
| query8 | Cross-Channel Sales | High | Compare sales across channels |
| query9 | Time-based Patterns | Low | Analyze sales patterns by time |
| query10 | Customer Lifetime Value | High | Calculate customer lifetime value |
| query11 | Simple Count | Low | Baseline count query |
| query12 | Date Range Aggregation | Low | Monthly sales aggregation |

## Configuration Examples

### Light Load Test
```python
results = tester.run_load_test(
    query_ids=["query11", "query12"],  # Simple queries
    num_iterations=5,
    num_threads=1,
    delay_between_queries=0.5
)
```

### Medium Load Test
```python
results = tester.run_load_test(
    query_ids=get_queries_by_complexity("medium"),
    num_iterations=20,
    num_threads=5,
    delay_between_queries=0.1
)
```

### Heavy Load Test
```python
results = tester.run_load_test(
    query_ids=list_query_ids(),  # All queries
    num_iterations=100,
    num_threads=20,
    delay_between_queries=0.0
)
```

## Troubleshooting

### Connection Issues
- Verify ClickHouse is accessible from your network
- Check port (8443 for HTTPS, 8123 for HTTP)
- Confirm credentials are correct
- Ensure firewall rules allow connection

### Query Failures
- Verify tables exist in the database
- Check table schemas match TPC-DS requirements
- Review error messages in failed query results
- Ensure sufficient permissions for the database user

### Performance Issues
- Start with low concurrency and increase gradually
- Use query complexity filtering to test incrementally
- Monitor ClickHouse server resources during tests
- Check network latency between client and server

## Best Practices

1. **Start Small**: Begin with simple queries and low concurrency
2. **Incremental Testing**: Gradually increase load to find limits
3. **Monitor Resources**: Watch ClickHouse CPU, memory, and disk I/O
4. **Analyze Results**: Review per-query statistics to identify bottlenecks
5. **Export Data**: Save results for comparison across test runs
6. **Use Appropriate Scale**: Match data volume to your use case

## Example Output

```json
{
  "timestamp": "2025-11-03T10:30:00",
  "metrics": {
    "total_queries": 100,
    "successful_queries": 98,
    "failed_queries": 2,
    "avg_query_time": 0.452,
    "p95_query_time": 1.234,
    "p99_query_time": 2.456,
    "queries_per_second": 22.5
  },
  "query_stats": {
    "query1": {
      "executions": 10,
      "successes": 10,
      "avg_duration": 0.523
    }
  }
}
```

## License

This tool is provided as-is for load testing purposes. TPC-DS is a trademark of the Transaction Processing Performance Council.

## Support

For issues or questions:
- Check ClickHouse documentation: https://clickhouse.com/docs
- Review TPC-DS specification: http://www.tpc.org/tpcds/
- Verify Streamlit setup: https://docs.streamlit.io/
