# Quick Start Guide - ClickHouse Load Testing

Get up and running with ClickHouse load testing in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- Access to a ClickHouse instance (local or cloud)
- TPC-DS schema loaded in ClickHouse (optional for testing)

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

This will install:
- `clickhouse-connect` - ClickHouse Python client
- `streamlit` - Web UI framework
- `pandas` - Data manipulation
- `plotly` - Visualizations

## Method 1: Using the Streamlit UI (Easiest)

### Step 1: Launch the UI
```bash
streamlit run streamlit_loadtest_ui.py
```

This will open a web browser with the load testing interface.

### Step 2: Configure Connection
In the sidebar:
- Enter your ClickHouse host (e.g., `abc123.us-east-1.aws.clickhouse.cloud`)
- Port: `8443` (for HTTPS) or `8123` (for HTTP)
- Username: typically `default`
- Password: your ClickHouse password
- Database: `default` or your database name
- Check "Use HTTPS" for cloud instances

Click **Test Connection** to verify.

### Step 3: Configure Load Test
In the main panel:
- **Number of Iterations**: How many times to run each query (start with 5-10)
- **Concurrent Threads**: Parallel execution threads (start with 1-2)
- **Delay Between Queries**: Pause between queries in seconds (0 for max speed)
- **Query Selection**: Choose "All Queries", by complexity, or select specific ones

### Step 4: Run Test
Click **🚀 Run Load Test**

Watch the progress and view results with interactive charts!

### Step 5: Export Results
Click **📥 Export Results** to download a JSON file with all metrics.

## Method 2: Using the Command Line

### Step 1: Create Configuration File
```bash
cp loadtest_config.example.json loadtest_config.json
```

Edit `loadtest_config.json` with your ClickHouse credentials:
```json
{
  "connection": {
    "host": "your-host.clickhouse.cloud",
    "port": 8443,
    "username": "default",
    "password": "your-password",
    "database": "default",
    "secure": true
  }
}
```

### Step 2: Run a Test
```bash
# Light load test (recommended first run)
python run_loadtest.py --config loadtest_config.json --test light_load

# Medium load test
python run_loadtest.py --config loadtest_config.json --test medium_load --export results.json

# Heavy load test
python run_loadtest.py --config loadtest_config.json --test heavy_load
```

### Step 3: View Results
Results are printed to console and optionally exported to JSON.

## Method 3: Using Python Code

Create a test script:

```python
from clickhouse_loadtest import ClickHouseLoadTester

# Create tester
tester = ClickHouseLoadTester(
    host="your-host.clickhouse.cloud",
    port=8443,
    username="default",
    password="your-password",
    database="default",
    secure=True
)

# Test connection
success, msg = tester.test_connection()
print(msg)

# Run test
results = tester.run_load_test(
    query_ids=["query11", "query12"],  # Simple queries
    num_iterations=10,
    num_threads=2
)

# Get metrics
metrics = tester.calculate_metrics(results)
print(f"QPS: {metrics.queries_per_second:.2f}")
print(f"P95: {metrics.p95_query_time:.3f}s")
```

## Testing Without TPC-DS Schema

If you don't have TPC-DS schema loaded yet, you can test the connection and framework:

### Option 1: Modify queries to use your existing tables
Edit `clickhouse_tpcds_queries.py` and add custom queries:

```python
"custom_query": {
    "name": "My Custom Query",
    "description": "Test query on my data",
    "sql": "SELECT count(*) FROM my_table",
    "complexity": "low"
}
```

### Option 2: Create minimal test tables
```sql
-- Quick test table
CREATE TABLE test_data (
    id UInt64,
    value String,
    timestamp DateTime
) ENGINE = MergeTree()
ORDER BY id;

-- Insert test data
INSERT INTO test_data SELECT
    number,
    concat('value_', toString(number)),
    now() - INTERVAL number SECOND
FROM numbers(1000000);
```

Then use a simple query:
```python
results = tester.run_load_test(
    query_ids=["query11"],  # Simple count query
    num_iterations=5,
    num_threads=1
)
```

## Understanding the Results

### Key Metrics

| Metric | What It Means | Good Value |
|--------|---------------|------------|
| **Success Rate** | % of queries that completed | >99% |
| **Avg Query Time** | Average execution time | Depends on query |
| **P95 Latency** | 95% of queries faster than this | <1s for simple queries |
| **QPS** | Queries per second | Higher is better |

### Interpreting Results

- **High P95/P99**: Some queries are outliers, investigate which ones
- **Low QPS**: Increase concurrency or check ClickHouse resources
- **Many Failures**: Check query compatibility with your schema
- **High Variance**: Inconsistent performance, investigate ClickHouse load

## Common Issues

### "Connection failed"
- Check host is reachable
- Verify port (8443 for HTTPS, 8123 for HTTP)
- Confirm credentials are correct
- Check firewall/security groups

### "Table doesn't exist"
- You need TPC-DS schema or custom queries
- See "Testing Without TPC-DS Schema" above

### "Query timeout"
- Queries may be too complex for your data size
- Start with simple queries (query11, query12)
- Increase query timeout in ClickHouse settings

### Streamlit won't start
- Check port 8501 is available
- Try: `streamlit run streamlit_loadtest_ui.py --server.port 8502`

## Next Steps

1. **Start Small**: Begin with 1 thread and simple queries
2. **Increase Load**: Gradually add threads and iterations
3. **Analyze Patterns**: Look for slow queries in the results
4. **Optimize**: Use insights to tune ClickHouse settings
5. **Benchmark**: Compare results across different configurations

## Example Session

```bash
# 1. Install
pip install -r requirements.txt

# 2. Launch UI
streamlit run streamlit_loadtest_ui.py

# 3. In browser:
#    - Configure connection
#    - Select "By Complexity" -> "low"
#    - Set iterations: 10, threads: 2
#    - Click "Run Load Test"
#    - View results!

# 4. Export results for analysis
#    - Click "Export Results"
#    - Save as "baseline_test.json"
```

## Tips for Best Results

1. **Warm-up runs**: First query may be slower (cold cache)
2. **Consistent environment**: Run tests when ClickHouse load is stable
3. **Monitor resources**: Watch ClickHouse CPU/memory during tests
4. **Multiple runs**: Run tests multiple times and average results
5. **Document configs**: Save your test configurations for comparison

## Getting Help

- Check `CLICKHOUSE_LOADTEST_README.md` for detailed documentation
- Review query definitions in `clickhouse_tpcds_queries.py`
- Examine sample config in `loadtest_config.example.json`

## Ready to Test?

```bash
# Quick test with UI
streamlit run streamlit_loadtest_ui.py
```

Happy load testing! 🔥
