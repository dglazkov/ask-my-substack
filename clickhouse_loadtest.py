"""
ClickHouse Load Testing Engine with TPC-DS Benchmark

This module provides load testing capabilities for ClickHouse using TPC-DS queries.
It supports concurrent query execution, metrics collection, and result analysis.
"""

import time
import threading
import queue
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Dict, Optional
import statistics
import json
import clickhouse_connect
from clickhouse_tpcds_queries import get_query, get_all_queries, list_query_ids


@dataclass
class QueryResult:
    """Data class for storing query execution results"""
    query_id: str
    query_name: str
    start_time: float
    end_time: float
    duration: float
    success: bool
    error_message: Optional[str] = None
    rows_returned: int = 0
    thread_id: int = 0


@dataclass
class LoadTestMetrics:
    """Aggregate metrics for the load test"""
    total_queries: int
    successful_queries: int
    failed_queries: int
    total_duration: float
    avg_query_time: float
    min_query_time: float
    max_query_time: float
    p50_query_time: float
    p95_query_time: float
    p99_query_time: float
    queries_per_second: float
    total_rows_returned: int


class ClickHouseLoadTester:
    """Main load testing class for ClickHouse"""

    def __init__(
        self,
        host: str,
        port: int = 8443,
        username: str = "default",
        password: str = "",
        database: str = "default",
        secure: bool = True
    ):
        """
        Initialize ClickHouse load tester

        Args:
            host: ClickHouse host
            port: ClickHouse port (8443 for HTTPS, 8123 for HTTP)
            username: Database username
            password: Database password
            database: Database name
            secure: Use HTTPS connection
        """
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.database = database
        self.secure = secure
        self.results: List[QueryResult] = []
        self.is_running = False

    def get_client(self):
        """Create a ClickHouse client connection"""
        try:
            client = clickhouse_connect.get_client(
                host=self.host,
                port=self.port,
                username=self.username,
                password=self.password,
                database=self.database,
                secure=self.secure
            )
            return client
        except Exception as e:
            raise ConnectionError(f"Failed to connect to ClickHouse: {str(e)}")

    def test_connection(self):
        """Test the connection to ClickHouse"""
        try:
            client = self.get_client()
            result = client.command("SELECT 1")
            return True, "Connection successful"
        except Exception as e:
            return False, f"Connection failed: {str(e)}"

    def execute_query(self, query_id: str, thread_id: int = 0) -> QueryResult:
        """
        Execute a single query and record metrics

        Args:
            query_id: ID of the query to execute
            thread_id: Thread identifier for concurrent execution

        Returns:
            QueryResult with execution metrics
        """
        query_info = get_query(query_id)
        if not query_info:
            return QueryResult(
                query_id=query_id,
                query_name="Unknown",
                start_time=time.time(),
                end_time=time.time(),
                duration=0,
                success=False,
                error_message=f"Query ID '{query_id}' not found",
                thread_id=thread_id
            )

        start_time = time.time()
        try:
            client = self.get_client()
            result = client.query(query_info["sql"])
            end_time = time.time()

            return QueryResult(
                query_id=query_id,
                query_name=query_info["name"],
                start_time=start_time,
                end_time=end_time,
                duration=end_time - start_time,
                success=True,
                rows_returned=result.row_count if hasattr(result, 'row_count') else 0,
                thread_id=thread_id
            )
        except Exception as e:
            end_time = time.time()
            return QueryResult(
                query_id=query_id,
                query_name=query_info["name"],
                start_time=start_time,
                end_time=end_time,
                duration=end_time - start_time,
                success=False,
                error_message=str(e),
                thread_id=thread_id
            )

    def _worker_thread(self, query_queue: queue.Queue, result_list: List[QueryResult], thread_id: int):
        """Worker thread for executing queries from the queue"""
        while self.is_running:
            try:
                query_id = query_queue.get(timeout=1)
                result = self.execute_query(query_id, thread_id)
                result_list.append(result)
                query_queue.task_done()
            except queue.Empty:
                continue

    def run_load_test(
        self,
        query_ids: Optional[List[str]] = None,
        num_iterations: int = 10,
        num_threads: int = 1,
        delay_between_queries: float = 0.0
    ) -> List[QueryResult]:
        """
        Run a load test with specified parameters

        Args:
            query_ids: List of query IDs to execute (None = all queries)
            num_iterations: Number of times to run each query
            num_threads: Number of concurrent threads
            delay_between_queries: Delay in seconds between queries

        Returns:
            List of QueryResult objects
        """
        if query_ids is None:
            query_ids = list_query_ids()

        # Create query queue
        query_queue = queue.Queue()
        for _ in range(num_iterations):
            for query_id in query_ids:
                query_queue.put(query_id)
                if delay_between_queries > 0:
                    time.sleep(delay_between_queries)

        # Start worker threads
        self.results = []
        self.is_running = True
        threads = []

        for i in range(num_threads):
            thread = threading.Thread(
                target=self._worker_thread,
                args=(query_queue, self.results, i)
            )
            thread.start()
            threads.append(thread)

        # Wait for all queries to complete
        query_queue.join()
        self.is_running = False

        for thread in threads:
            thread.join()

        return self.results

    def calculate_metrics(self, results: Optional[List[QueryResult]] = None) -> LoadTestMetrics:
        """
        Calculate aggregate metrics from query results

        Args:
            results: List of QueryResult objects (None = use self.results)

        Returns:
            LoadTestMetrics with calculated statistics
        """
        if results is None:
            results = self.results

        if not results:
            return LoadTestMetrics(
                total_queries=0,
                successful_queries=0,
                failed_queries=0,
                total_duration=0,
                avg_query_time=0,
                min_query_time=0,
                max_query_time=0,
                p50_query_time=0,
                p95_query_time=0,
                p99_query_time=0,
                queries_per_second=0,
                total_rows_returned=0
            )

        successful_results = [r for r in results if r.success]
        durations = [r.duration for r in successful_results]

        if not durations:
            durations = [0]

        total_duration = max([r.end_time for r in results]) - min([r.start_time for r in results])

        return LoadTestMetrics(
            total_queries=len(results),
            successful_queries=len(successful_results),
            failed_queries=len([r for r in results if not r.success]),
            total_duration=total_duration,
            avg_query_time=statistics.mean(durations),
            min_query_time=min(durations),
            max_query_time=max(durations),
            p50_query_time=statistics.median(durations),
            p95_query_time=statistics.quantiles(durations, n=20)[18] if len(durations) > 1 else durations[0],
            p99_query_time=statistics.quantiles(durations, n=100)[98] if len(durations) > 1 else durations[0],
            queries_per_second=len(successful_results) / total_duration if total_duration > 0 else 0,
            total_rows_returned=sum([r.rows_returned for r in successful_results])
        )

    def get_results_by_query(self, results: Optional[List[QueryResult]] = None) -> Dict:
        """
        Group results by query ID and calculate per-query statistics

        Args:
            results: List of QueryResult objects (None = use self.results)

        Returns:
            Dictionary with per-query statistics
        """
        if results is None:
            results = self.results

        query_stats = {}
        for result in results:
            if result.query_id not in query_stats:
                query_stats[result.query_id] = {
                    "query_name": result.query_name,
                    "executions": 0,
                    "successes": 0,
                    "failures": 0,
                    "durations": [],
                    "total_rows": 0
                }

            stats = query_stats[result.query_id]
            stats["executions"] += 1
            if result.success:
                stats["successes"] += 1
                stats["durations"].append(result.duration)
                stats["total_rows"] += result.rows_returned
            else:
                stats["failures"] += 1

        # Calculate statistics for each query
        for query_id, stats in query_stats.items():
            if stats["durations"]:
                stats["avg_duration"] = statistics.mean(stats["durations"])
                stats["min_duration"] = min(stats["durations"])
                stats["max_duration"] = max(stats["durations"])
                stats["median_duration"] = statistics.median(stats["durations"])
            else:
                stats["avg_duration"] = 0
                stats["min_duration"] = 0
                stats["max_duration"] = 0
                stats["median_duration"] = 0

            # Remove raw durations list for cleaner output
            del stats["durations"]

        return query_stats

    def export_results(self, filename: str, results: Optional[List[QueryResult]] = None):
        """
        Export results to JSON file

        Args:
            filename: Output filename
            results: List of QueryResult objects (None = use self.results)
        """
        if results is None:
            results = self.results

        data = {
            "timestamp": datetime.now().isoformat(),
            "metrics": asdict(self.calculate_metrics(results)),
            "query_stats": self.get_results_by_query(results),
            "raw_results": [asdict(r) for r in results]
        }

        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)


def main():
    """Example usage of the load tester"""
    # Example configuration
    tester = ClickHouseLoadTester(
        host="your-clickhouse-host.cloud",
        port=8443,
        username="default",
        password="your-password",
        database="default",
        secure=True
    )

    # Test connection
    success, message = tester.test_connection()
    print(f"Connection test: {message}")

    if success:
        # Run load test
        print("\nRunning load test...")
        results = tester.run_load_test(
            query_ids=["query11", "query12"],  # Start with simple queries
            num_iterations=5,
            num_threads=2
        )

        # Calculate and display metrics
        metrics = tester.calculate_metrics()
        print(f"\nLoad Test Results:")
        print(f"Total Queries: {metrics.total_queries}")
        print(f"Successful: {metrics.successful_queries}")
        print(f"Failed: {metrics.failed_queries}")
        print(f"Avg Query Time: {metrics.avg_query_time:.3f}s")
        print(f"P95 Query Time: {metrics.p95_query_time:.3f}s")
        print(f"QPS: {metrics.queries_per_second:.2f}")

        # Export results
        tester.export_results("loadtest_results.json")
        print("\nResults exported to loadtest_results.json")


if __name__ == "__main__":
    main()
