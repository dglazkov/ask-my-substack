"""
Streamlit UI for ClickHouse Load Testing with TPC-DS Benchmark

This provides an interactive web interface to:
- Configure and run load tests
- Monitor test progress in real-time
- Visualize results and metrics
- Export test data
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import time
from clickhouse_loadtest import ClickHouseLoadTester, QueryResult
from clickhouse_tpcds_queries import get_all_queries, get_queries_by_complexity


# Page configuration
st.set_page_config(
    page_title="ClickHouse Load Tester",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_session_state():
    """Initialize session state variables"""
    if 'test_results' not in st.session_state:
        st.session_state.test_results = None
    if 'test_running' not in st.session_state:
        st.session_state.test_running = False
    if 'tester' not in st.session_state:
        st.session_state.tester = None
    if 'connection_tested' not in st.session_state:
        st.session_state.connection_tested = False
    if 'connection_status' not in st.session_state:
        st.session_state.connection_status = None


def create_connection_sidebar():
    """Create sidebar with connection configuration"""
    st.sidebar.title("ClickHouse Connection")

    with st.sidebar.expander("Connection Settings", expanded=True):
        host = st.text_input(
            "Host",
            value=st.session_state.get('ch_host', ''),
            help="ClickHouse host address"
        )
        port = st.number_input(
            "Port",
            value=st.session_state.get('ch_port', 8443),
            min_value=1,
            max_value=65535,
            help="ClickHouse port (8443 for HTTPS, 8123 for HTTP)"
        )
        username = st.text_input(
            "Username",
            value=st.session_state.get('ch_username', 'default'),
            help="Database username"
        )
        password = st.text_input(
            "Password",
            value=st.session_state.get('ch_password', ''),
            type="password",
            help="Database password"
        )
        database = st.text_input(
            "Database",
            value=st.session_state.get('ch_database', 'default'),
            help="Database name"
        )
        secure = st.checkbox(
            "Use HTTPS",
            value=st.session_state.get('ch_secure', True),
            help="Use secure HTTPS connection"
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Test Connection", use_container_width=True):
                if not host:
                    st.error("Please enter a host")
                else:
                    try:
                        tester = ClickHouseLoadTester(
                            host=host,
                            port=port,
                            username=username,
                            password=password,
                            database=database,
                            secure=secure
                        )
                        success, message = tester.test_connection()
                        st.session_state.connection_tested = success
                        st.session_state.connection_status = message
                        st.session_state.tester = tester if success else None

                        # Save connection settings
                        st.session_state.ch_host = host
                        st.session_state.ch_port = port
                        st.session_state.ch_username = username
                        st.session_state.ch_password = password
                        st.session_state.ch_database = database
                        st.session_state.ch_secure = secure

                        if success:
                            st.success(message)
                        else:
                            st.error(message)
                    except Exception as e:
                        st.error(f"Connection error: {str(e)}")
                        st.session_state.connection_tested = False

        with col2:
            if st.button("Clear", use_container_width=True):
                st.session_state.connection_tested = False
                st.session_state.tester = None
                st.rerun()

    if st.session_state.connection_tested:
        st.sidebar.success("✓ Connected")
    else:
        st.sidebar.warning("⚠ Not connected")


def create_load_test_config():
    """Create load test configuration panel"""
    st.header("Load Test Configuration")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Test Parameters")

        num_iterations = st.number_input(
            "Number of Iterations",
            min_value=1,
            max_value=1000,
            value=10,
            help="Number of times to execute each selected query"
        )

        num_threads = st.number_input(
            "Concurrent Threads",
            min_value=1,
            max_value=100,
            value=1,
            help="Number of concurrent threads executing queries"
        )

        delay = st.number_input(
            "Delay Between Queries (seconds)",
            min_value=0.0,
            max_value=10.0,
            value=0.0,
            step=0.1,
            help="Delay between query submissions"
        )

    with col2:
        st.subheader("Query Selection")

        all_queries = get_all_queries()

        selection_mode = st.radio(
            "Selection Mode",
            ["All Queries", "By Complexity", "Custom Selection"]
        )

        selected_queries = []

        if selection_mode == "All Queries":
            selected_queries = list(all_queries.keys())
            st.info(f"Selected {len(selected_queries)} queries")

        elif selection_mode == "By Complexity":
            complexity = st.selectbox(
                "Complexity Level",
                ["low", "medium", "high"]
            )
            complexity_queries = get_queries_by_complexity(complexity)
            selected_queries = list(complexity_queries.keys())
            st.info(f"Selected {len(selected_queries)} {complexity} complexity queries")

        else:  # Custom Selection
            query_options = {
                f"{qid}: {info['name']} ({info['complexity']})": qid
                for qid, info in all_queries.items()
            }
            selected_labels = st.multiselect(
                "Select Queries",
                options=list(query_options.keys()),
                default=list(query_options.keys())[:3]
            )
            selected_queries = [query_options[label] for label in selected_labels]

    return {
        'query_ids': selected_queries,
        'num_iterations': num_iterations,
        'num_threads': num_threads,
        'delay_between_queries': delay
    }


def run_load_test(config):
    """Execute the load test with given configuration"""
    if not st.session_state.tester:
        st.error("Please test the connection first")
        return None

    try:
        with st.spinner("Running load test..."):
            progress_bar = st.progress(0)
            status_text = st.empty()

            tester = st.session_state.tester

            # Estimate total queries
            total_queries = len(config['query_ids']) * config['num_iterations']
            status_text.text(f"Executing {total_queries} queries...")

            # Run the test
            start_time = time.time()
            results = tester.run_load_test(**config)
            end_time = time.time()

            progress_bar.progress(100)
            status_text.text(f"Completed in {end_time - start_time:.2f} seconds")

            return results

    except Exception as e:
        st.error(f"Load test failed: {str(e)}")
        return None


def display_metrics(metrics):
    """Display key metrics in a dashboard layout"""
    st.header("Test Results")

    # Top-level metrics
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Queries", metrics.total_queries)

    with col2:
        st.metric(
            "Success Rate",
            f"{(metrics.successful_queries / metrics.total_queries * 100):.1f}%",
            delta=f"{metrics.successful_queries} / {metrics.total_queries}"
        )

    with col3:
        st.metric("Avg Query Time", f"{metrics.avg_query_time:.3f}s")

    with col4:
        st.metric("P95 Latency", f"{metrics.p95_query_time:.3f}s")

    with col5:
        st.metric("QPS", f"{metrics.queries_per_second:.2f}")

    # Detailed metrics
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Latency Percentiles")
        percentile_data = pd.DataFrame({
            'Percentile': ['Min', 'P50', 'P95', 'P99', 'Max'],
            'Time (seconds)': [
                metrics.min_query_time,
                metrics.p50_query_time,
                metrics.p95_query_time,
                metrics.p99_query_time,
                metrics.max_query_time
            ]
        })
        st.dataframe(percentile_data, use_container_width=True, hide_index=True)

    with col2:
        st.subheader("Summary Statistics")
        summary_data = pd.DataFrame({
            'Metric': ['Total Duration', 'Failed Queries', 'Total Rows Returned'],
            'Value': [
                f"{metrics.total_duration:.2f}s",
                metrics.failed_queries,
                f"{metrics.total_rows_returned:,}"
            ]
        })
        st.dataframe(summary_data, use_container_width=True, hide_index=True)


def display_visualizations(results, query_stats):
    """Create visualizations for test results"""
    st.header("Visualizations")

    # Query duration distribution
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Query Duration Distribution")
        df_results = pd.DataFrame([vars(r) for r in results if r.success])
        if not df_results.empty:
            fig = px.histogram(
                df_results,
                x='duration',
                nbins=30,
                title="Distribution of Query Execution Times",
                labels={'duration': 'Duration (seconds)', 'count': 'Frequency'}
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No successful queries to display")

    with col2:
        st.subheader("Query Performance Comparison")
        if query_stats:
            query_perf_data = pd.DataFrame([
                {
                    'Query': stats['query_name'],
                    'Avg Duration': stats['avg_duration'],
                    'Executions': stats['executions']
                }
                for query_id, stats in query_stats.items()
            ])
            fig = px.bar(
                query_perf_data,
                x='Query',
                y='Avg Duration',
                title="Average Duration by Query",
                labels={'Avg Duration': 'Avg Duration (seconds)'}
            )
            st.plotly_chart(fig, use_container_width=True)

    # Timeline visualization
    st.subheader("Query Execution Timeline")
    if not df_results.empty:
        df_results['start_datetime'] = pd.to_datetime(df_results['start_time'], unit='s')
        df_results['end_datetime'] = pd.to_datetime(df_results['end_time'], unit='s')

        fig = px.timeline(
            df_results.head(100),  # Limit to first 100 for performance
            x_start='start_datetime',
            x_end='end_datetime',
            y='query_name',
            color='thread_id',
            title="Query Execution Timeline (First 100 queries)",
            labels={'thread_id': 'Thread ID'}
        )
        fig.update_yaxes(categoryorder='total ascending')
        st.plotly_chart(fig, use_container_width=True)

    # Per-query statistics table
    st.subheader("Per-Query Statistics")
    if query_stats:
        query_stats_df = pd.DataFrame([
            {
                'Query ID': qid,
                'Query Name': stats['query_name'],
                'Executions': stats['executions'],
                'Successes': stats['successes'],
                'Failures': stats['failures'],
                'Avg Duration (s)': f"{stats['avg_duration']:.3f}",
                'Min Duration (s)': f"{stats['min_duration']:.3f}",
                'Max Duration (s)': f"{stats['max_duration']:.3f}",
                'Total Rows': stats['total_rows']
            }
            for qid, stats in query_stats.items()
        ])
        st.dataframe(query_stats_df, use_container_width=True, hide_index=True)


def display_query_details():
    """Display available TPC-DS queries"""
    st.header("Available TPC-DS Queries")

    queries = get_all_queries()

    for qid, qinfo in queries.items():
        with st.expander(f"{qid}: {qinfo['name']} ({qinfo['complexity']} complexity)"):
            st.write(f"**Description:** {qinfo['description']}")
            st.code(qinfo['sql'], language='sql')


def export_results(results, metrics, query_stats):
    """Export results to JSON"""
    data = {
        "timestamp": datetime.now().isoformat(),
        "metrics": vars(metrics),
        "query_stats": query_stats,
        "raw_results": [vars(r) for r in results]
    }

    json_str = json.dumps(data, indent=2, default=str)
    return json_str


def main():
    """Main application"""
    initialize_session_state()

    st.title("🔥 ClickHouse Load Tester")
    st.markdown("**TPC-DS Benchmark Load Testing Tool**")

    # Sidebar for connection
    create_connection_sidebar()

    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["Run Load Test", "Query Reference", "About"])

    with tab1:
        if not st.session_state.connection_tested:
            st.warning("⚠ Please configure and test your ClickHouse connection in the sidebar first")
        else:
            # Configuration
            config = create_load_test_config()

            # Run button
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                run_button = st.button(
                    "🚀 Run Load Test",
                    type="primary",
                    use_container_width=True,
                    disabled=st.session_state.test_running or not config['query_ids']
                )

            with col2:
                if st.session_state.test_results:
                    json_data = export_results(
                        st.session_state.test_results['results'],
                        st.session_state.test_results['metrics'],
                        st.session_state.test_results['query_stats']
                    )
                    st.download_button(
                        "📥 Export Results",
                        data=json_data,
                        file_name=f"loadtest_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json",
                        use_container_width=True
                    )

            with col3:
                if st.button("🗑 Clear Results", use_container_width=True):
                    st.session_state.test_results = None
                    st.rerun()

            if not config['query_ids']:
                st.warning("Please select at least one query to run")

            # Run test
            if run_button:
                st.session_state.test_running = True
                results = run_load_test(config)
                st.session_state.test_running = False

                if results:
                    tester = st.session_state.tester
                    metrics = tester.calculate_metrics(results)
                    query_stats = tester.get_results_by_query(results)

                    st.session_state.test_results = {
                        'results': results,
                        'metrics': metrics,
                        'query_stats': query_stats
                    }
                    st.success("Load test completed successfully!")
                    st.rerun()

            # Display results
            if st.session_state.test_results:
                st.divider()
                display_metrics(st.session_state.test_results['metrics'])
                st.divider()
                display_visualizations(
                    st.session_state.test_results['results'],
                    st.session_state.test_results['query_stats']
                )

    with tab2:
        display_query_details()

    with tab3:
        st.header("About")
        st.markdown("""
        ## ClickHouse Load Tester

        This tool provides comprehensive load testing capabilities for ClickHouse databases
        using the TPC-DS benchmark.

        ### Features
        - **TPC-DS Benchmark**: Industry-standard decision support benchmark
        - **Concurrent Execution**: Multi-threaded query execution
        - **Real-time Metrics**: Track query performance and throughput
        - **Visualization**: Interactive charts and graphs
        - **Export Capability**: Save results for analysis

        ### TPC-DS Benchmark
        The TPC-DS benchmark is designed to evaluate the performance of decision support systems.
        It consists of complex SQL queries that represent real-world business intelligence workloads.

        ### Usage
        1. Configure your ClickHouse connection in the sidebar
        2. Test the connection
        3. Select queries and configure test parameters
        4. Run the load test
        5. Analyze results and export data

        ### Requirements
        - ClickHouse database with appropriate schema
        - Network access to ClickHouse instance
        - Valid credentials

        ### Metrics Explained
        - **QPS**: Queries Per Second
        - **P95/P99**: 95th/99th percentile latency
        - **Success Rate**: Percentage of successful queries
        """)


if __name__ == "__main__":
    main()
