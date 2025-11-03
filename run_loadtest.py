#!/usr/bin/env python3
"""
Simplified script to run ClickHouse load tests from config file

Usage:
    python run_loadtest.py --config loadtest_config.json --test medium_load
    python run_loadtest.py --config loadtest_config.json --test heavy_load --export results.json
"""

import argparse
import json
import sys
from clickhouse_loadtest import ClickHouseLoadTester
from clickhouse_tpcds_queries import get_queries_by_complexity


def load_config(config_file):
    """Load configuration from JSON file"""
    try:
        with open(config_file, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Config file '{config_file}' not found")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in config file: {e}")
        sys.exit(1)


def create_tester(connection_config):
    """Create ClickHouseLoadTester from connection config"""
    return ClickHouseLoadTester(
        host=connection_config['host'],
        port=connection_config.get('port', 8443),
        username=connection_config.get('username', 'default'),
        password=connection_config.get('password', ''),
        database=connection_config.get('database', 'default'),
        secure=connection_config.get('secure', True)
    )


def run_test(tester, test_config):
    """Run load test with given configuration"""
    # Handle complexity filter
    if 'complexity_filter' in test_config:
        complexity = test_config['complexity_filter']
        query_ids = list(get_queries_by_complexity(complexity).keys())
        print(f"Using {complexity} complexity queries: {query_ids}")
    else:
        query_ids = test_config.get('query_ids', None)

    # Run the test
    print(f"\nRunning load test: {test_config.get('description', 'No description')}")
    print(f"Iterations: {test_config['num_iterations']}")
    print(f"Threads: {test_config['num_threads']}")
    print(f"Delay: {test_config.get('delay_between_queries', 0.0)}s")

    if query_ids:
        print(f"Queries: {len(query_ids)} selected")
    else:
        print("Queries: All available queries")

    results = tester.run_load_test(
        query_ids=query_ids,
        num_iterations=test_config['num_iterations'],
        num_threads=test_config['num_threads'],
        delay_between_queries=test_config.get('delay_between_queries', 0.0)
    )

    return results


def print_results(tester, results):
    """Print summary of results"""
    metrics = tester.calculate_metrics(results)
    query_stats = tester.get_results_by_query(results)

    print("\n" + "="*60)
    print("LOAD TEST RESULTS")
    print("="*60)

    print(f"\nOverall Metrics:")
    print(f"  Total Queries:      {metrics.total_queries}")
    print(f"  Successful:         {metrics.successful_queries}")
    print(f"  Failed:             {metrics.failed_queries}")
    print(f"  Success Rate:       {(metrics.successful_queries/metrics.total_queries*100):.1f}%")
    print(f"  Total Duration:     {metrics.total_duration:.2f}s")

    print(f"\nLatency Metrics:")
    print(f"  Average:            {metrics.avg_query_time:.3f}s")
    print(f"  Minimum:            {metrics.min_query_time:.3f}s")
    print(f"  Median (P50):       {metrics.p50_query_time:.3f}s")
    print(f"  P95:                {metrics.p95_query_time:.3f}s")
    print(f"  P99:                {metrics.p99_query_time:.3f}s")
    print(f"  Maximum:            {metrics.max_query_time:.3f}s")

    print(f"\nThroughput:")
    print(f"  Queries/Second:     {metrics.queries_per_second:.2f}")
    print(f"  Total Rows:         {metrics.total_rows_returned:,}")

    print(f"\nPer-Query Statistics:")
    print(f"  {'Query ID':<12} {'Name':<30} {'Exec':<6} {'Succ':<6} {'Fail':<6} {'Avg(s)':<8}")
    print(f"  {'-'*12} {'-'*30} {'-'*6} {'-'*6} {'-'*6} {'-'*8}")
    for qid, stats in query_stats.items():
        print(f"  {qid:<12} {stats['query_name'][:30]:<30} {stats['executions']:<6} "
              f"{stats['successes']:<6} {stats['failures']:<6} {stats['avg_duration']:<8.3f}")

    print("\n" + "="*60)


def main():
    parser = argparse.ArgumentParser(
        description='Run ClickHouse load tests from configuration file'
    )
    parser.add_argument(
        '--config',
        required=True,
        help='Path to configuration JSON file'
    )
    parser.add_argument(
        '--test',
        required=True,
        help='Name of test configuration to run (from config file)'
    )
    parser.add_argument(
        '--export',
        help='Path to export results JSON file (optional)'
    )
    parser.add_argument(
        '--no-connection-test',
        action='store_true',
        help='Skip connection test before running load test'
    )

    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}...")
    config = load_config(args.config)

    # Get test configuration
    if args.test not in config.get('test_configurations', {}):
        print(f"Error: Test configuration '{args.test}' not found in config file")
        print(f"Available tests: {list(config.get('test_configurations', {}).keys())}")
        sys.exit(1)

    test_config = config['test_configurations'][args.test]
    connection_config = config['connection']

    # Create tester
    print("Creating ClickHouse connection...")
    tester = create_tester(connection_config)

    # Test connection
    if not args.no_connection_test:
        print("Testing connection...")
        success, message = tester.test_connection()
        if not success:
            print(f"Connection failed: {message}")
            sys.exit(1)
        print(f"Connection successful: {message}")

    # Run test
    try:
        results = run_test(tester, test_config)

        # Print results
        print_results(tester, results)

        # Export if requested
        if args.export:
            print(f"\nExporting results to {args.export}...")
            tester.export_results(args.export, results)
            print("Export complete!")

        # Exit with status based on failures
        metrics = tester.calculate_metrics(results)
        if metrics.failed_queries > 0:
            print(f"\nWarning: {metrics.failed_queries} queries failed")
            sys.exit(1)
        else:
            print("\nAll queries completed successfully!")
            sys.exit(0)

    except KeyboardInterrupt:
        print("\n\nLoad test interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\nError during load test: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
