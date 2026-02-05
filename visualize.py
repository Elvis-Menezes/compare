#!/usr/bin/env python3
"""
Visualization Module for Parlant vs LangGraph Latency Comparison.

This module generates visualizations from experiment results:
1. Box plot - Latency distribution by framework
2. Line chart - Latency over runs
3. Grouped bar chart - Average latency per journey
4. Heatmap - Turn-by-turn latency
"""

import argparse
import os
import sys
from typing import Optional

# Check for required dependencies
MISSING_DEPS = []
try:
    import pandas as pd
except ImportError:
    MISSING_DEPS.append("pandas")
    pd = None

try:
    import numpy as np
except ImportError:
    MISSING_DEPS.append("numpy")
    np = None

try:
    import matplotlib.pyplot as plt
except ImportError:
    MISSING_DEPS.append("matplotlib")
    plt = None

try:
    import seaborn as sns
except ImportError:
    MISSING_DEPS.append("seaborn")
    sns = None

try:
    from scipy import stats
except ImportError:
    MISSING_DEPS.append("scipy")
    stats = None

from config import EXPERIMENT_CONFIG, FRAMEWORK_PARLANT, FRAMEWORK_LANGGRAPH
from measure import ExperimentResults, compute_statistics, format_statistics


def check_dependencies():
    """Check if required dependencies are installed."""
    if MISSING_DEPS:
        print("Missing required dependencies:")
        for dep in MISSING_DEPS:
            print(f"  - {dep}")
        print("\nInstall them with:")
        print(f"  pip install {' '.join(MISSING_DEPS)}")
        return False
    return True


def load_results(filepath: str):
    """
    Load experiment results into a DataFrame or list of dicts.
    
    Args:
        filepath: Path to raw_results.json or summary.csv
        
    Returns:
        DataFrame (if pandas available) or list of dicts with experiment measurements
    """
    if filepath.endswith('.json'):
        results = ExperimentResults.load_json(filepath)
        measurements = results.get_non_warmup_measurements()
        
        data = []
        for m in measurements:
            data.append({
                'framework': m.framework,
                'journey_id': m.journey_id,
                'run_number': m.run_number,
                'turn_number': m.turn_number,
                'latency_ms': m.latency_ms,
                'response_length': m.response_length,
                'timestamp': m.timestamp,
            })
        
        if pd is not None:
            return pd.DataFrame(data)
        return data
    
    elif filepath.endswith('.csv'):
        if pd is not None:
            return pd.read_csv(filepath)
        # Manual CSV parsing
        import csv
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            data = []
            for row in reader:
                row['latency_ms'] = float(row['latency_ms'])
                row['run_number'] = int(row['run_number'])
                row['turn_number'] = int(row['turn_number'])
                row['response_length'] = int(row['response_length'])
                data.append(row)
        return data
    
    else:
        raise ValueError(f"Unsupported file format: {filepath}")


def create_box_plot(df, ax) -> None:
    """
    Create box plot comparing latency distributions.
    
    Shows median, quartiles, and outliers for each framework.
    """
    # Create box plot with custom colors
    palette = {FRAMEWORK_PARLANT: '#3498db', FRAMEWORK_LANGGRAPH: '#e74c3c'}
    
    sns.boxplot(
        data=df,
        x='framework',
        y='latency_ms',
        palette=palette,
        ax=ax,
        width=0.5,
    )
    
    # Add strip plot for individual points
    sns.stripplot(
        data=df,
        x='framework',
        y='latency_ms',
        color='black',
        alpha=0.3,
        size=3,
        ax=ax,
    )
    
    ax.set_title('Latency Distribution by Framework', fontsize=12, fontweight='bold')
    ax.set_xlabel('Framework')
    ax.set_ylabel('Latency (ms)')
    
    # Add mean markers
    means = df.groupby('framework')['latency_ms'].mean()
    for i, (framework, mean) in enumerate(means.items()):
        ax.scatter(i, mean, color='white', edgecolor='black', s=100, 
                  marker='D', zorder=5, label=f'Mean' if i == 0 else None)
        ax.annotate(f'{mean:.1f}', (i, mean), textcoords="offset points",
                   xytext=(10, 0), fontsize=9)
    
    ax.legend(loc='upper right')


def create_line_chart(df, ax) -> None:
    """
    Create line chart showing latency over runs.
    
    Helps detect trends, warm-up effects, and stability.
    """
    # Calculate mean latency per run for each framework
    run_means = df.groupby(['framework', 'run_number'])['latency_ms'].mean().reset_index()
    
    colors = {FRAMEWORK_PARLANT: '#3498db', FRAMEWORK_LANGGRAPH: '#e74c3c'}
    
    for framework in [FRAMEWORK_PARLANT, FRAMEWORK_LANGGRAPH]:
        fw_data = run_means[run_means['framework'] == framework]
        ax.plot(
            fw_data['run_number'],
            fw_data['latency_ms'],
            marker='o',
            markersize=4,
            label=framework.capitalize(),
            color=colors[framework],
            linewidth=1.5,
            alpha=0.8,
        )
        
        # Add trend line
        z = np.polyfit(fw_data['run_number'], fw_data['latency_ms'], 1)
        p = np.poly1d(z)
        ax.plot(
            fw_data['run_number'],
            p(fw_data['run_number']),
            '--',
            color=colors[framework],
            alpha=0.5,
            linewidth=1,
        )
    
    ax.set_title('Latency Over Runs', fontsize=12, fontweight='bold')
    ax.set_xlabel('Run Number')
    ax.set_ylabel('Mean Latency (ms)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)


def create_bar_chart(df, ax) -> None:
    """
    Create grouped bar chart showing average latency per journey.
    
    Includes error bars for 95% confidence interval.
    """
    # Calculate mean and CI per journey and framework
    journey_stats = df.groupby(['journey_id', 'framework']).agg({
        'latency_ms': ['mean', 'std', 'count']
    }).reset_index()
    journey_stats.columns = ['journey_id', 'framework', 'mean', 'std', 'count']
    
    # Calculate 95% CI
    journey_stats['ci'] = 1.96 * journey_stats['std'] / np.sqrt(journey_stats['count'])
    
    # Pivot for plotting
    pivot_mean = journey_stats.pivot(index='journey_id', columns='framework', values='mean')
    pivot_ci = journey_stats.pivot(index='journey_id', columns='framework', values='ci')
    
    x = np.arange(len(pivot_mean.index))
    width = 0.35
    
    colors = {FRAMEWORK_PARLANT: '#3498db', FRAMEWORK_LANGGRAPH: '#e74c3c'}
    
    bars1 = ax.bar(
        x - width/2,
        pivot_mean[FRAMEWORK_PARLANT],
        width,
        yerr=pivot_ci[FRAMEWORK_PARLANT],
        label='Parlant',
        color=colors[FRAMEWORK_PARLANT],
        capsize=5,
    )
    bars2 = ax.bar(
        x + width/2,
        pivot_mean[FRAMEWORK_LANGGRAPH],
        width,
        yerr=pivot_ci[FRAMEWORK_LANGGRAPH],
        label='LangGraph',
        color=colors[FRAMEWORK_LANGGRAPH],
        capsize=5,
    )
    
    ax.set_title('Average Latency per Journey', fontsize=12, fontweight='bold')
    ax.set_xlabel('Journey')
    ax.set_ylabel('Mean Latency (ms)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Journey {j}' for j in pivot_mean.index])
    ax.legend(loc='upper right')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)


def create_heatmap(df, ax) -> None:
    """
    Create heatmap showing turn-by-turn latency.
    
    Helps identify which conversation turns are slower.
    """
    # Pivot table for heatmap
    heatmap_data = df.pivot_table(
        values='latency_ms',
        index='framework',
        columns='turn_number',
        aggfunc='mean'
    )
    
    # Create heatmap
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt='.0f',
        cmap='YlOrRd',
        ax=ax,
        cbar_kws={'label': 'Latency (ms)'},
    )
    
    ax.set_title('Turn-by-Turn Latency (ms)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Turn Number')
    ax.set_ylabel('Framework')
    
    # Capitalize framework labels
    ax.set_yticklabels([label.get_text().capitalize() for label in ax.get_yticklabels()])


def generate_visualizations(df, output_path: str) -> None:
    """
    Generate all visualizations and save to file.
    
    Creates a 2x2 grid with:
    - Box plot (top-left)
    - Line chart (top-right)
    - Bar chart (bottom-left)
    - Heatmap (bottom-right)
    """
    # Set style
    sns.set_style('whitegrid')
    plt.rcParams['figure.facecolor'] = 'white'
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Parlant vs LangGraph Latency Comparison', fontsize=14, fontweight='bold', y=1.02)
    
    # Create each plot
    create_box_plot(df, axes[0, 0])
    create_line_chart(df, axes[0, 1])
    create_bar_chart(df, axes[1, 0])
    create_heatmap(df, axes[1, 1])
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to {output_path}")
    
    # Close figure to free memory
    plt.close(fig)


def generate_statistical_summary(data, output_path: str) -> str:
    """
    Generate statistical summary and save to file.
    
    Includes:
    - Descriptive statistics
    - Statistical tests (if scipy available)
    - Effect size
    
    Args:
        data: DataFrame or list of dicts
        output_path: Path to save summary
    """
    import statistics
    import math
    
    # Convert to list if DataFrame
    if pd is not None and isinstance(data, pd.DataFrame):
        df = data
        use_pandas = True
    else:
        df = data
        use_pandas = False
    
    lines = []
    lines.append("=" * 70)
    lines.append("PARLANT vs LANGGRAPH LATENCY EXPERIMENT - STATISTICAL SUMMARY")
    lines.append("=" * 70)
    lines.append("")
    
    # Descriptive statistics
    lines.append("DESCRIPTIVE STATISTICS")
    lines.append("-" * 70)
    
    # Extract data by framework
    if use_pandas:
        parlant_latencies = df[df['framework'] == FRAMEWORK_PARLANT]['latency_ms'].tolist()
        langgraph_latencies = df[df['framework'] == FRAMEWORK_LANGGRAPH]['latency_ms'].tolist()
    else:
        parlant_latencies = [d['latency_ms'] for d in df if d['framework'] == FRAMEWORK_PARLANT]
        langgraph_latencies = [d['latency_ms'] for d in df if d['framework'] == FRAMEWORK_LANGGRAPH]
    
    for framework, latencies in [(FRAMEWORK_PARLANT, parlant_latencies), 
                                  (FRAMEWORK_LANGGRAPH, langgraph_latencies)]:
        if not latencies:
            continue
            
        sorted_lat = sorted(latencies)
        n = len(latencies)
        p25_idx = int(n * 0.25)
        p75_idx = int(n * 0.75)
        p95_idx = int(n * 0.95)
        
        lines.append(f"\n{framework.upper()}")
        lines.append(f"  Count:    {n}")
        lines.append(f"  Mean:     {statistics.mean(latencies):.2f} ms")
        lines.append(f"  Median:   {statistics.median(latencies):.2f} ms")
        lines.append(f"  Std Dev:  {statistics.stdev(latencies) if n > 1 else 0:.2f} ms")
        lines.append(f"  Min:      {min(latencies):.2f} ms")
        lines.append(f"  Max:      {max(latencies):.2f} ms")
        lines.append(f"  P25:      {sorted_lat[p25_idx]:.2f} ms")
        lines.append(f"  P75:      {sorted_lat[p75_idx]:.2f} ms")
        lines.append(f"  P95:      {sorted_lat[min(p95_idx, n-1)]:.2f} ms")
    
    # Statistical tests (if scipy available)
    lines.append("\n" + "=" * 70)
    lines.append("STATISTICAL TESTS")
    lines.append("-" * 70)
    
    if stats is not None and parlant_latencies and langgraph_latencies:
        # Normality test (Shapiro-Wilk)
        lines.append("\nNormality Test (Shapiro-Wilk):")
        
        # Sample if too large
        import random
        random.seed(42)
        parlant_sample = random.sample(parlant_latencies, min(len(parlant_latencies), 5000))
        langgraph_sample = random.sample(langgraph_latencies, min(len(langgraph_latencies), 5000))
        
        _, p_parlant = stats.shapiro(parlant_sample)
        _, p_langgraph = stats.shapiro(langgraph_sample)
        
        lines.append(f"  Parlant:   p-value = {p_parlant:.4f} {'(normal)' if p_parlant > 0.05 else '(non-normal)'}")
        lines.append(f"  LangGraph: p-value = {p_langgraph:.4f} {'(normal)' if p_langgraph > 0.05 else '(non-normal)'}")
        
        # Choose appropriate test
        if p_parlant > 0.05 and p_langgraph > 0.05:
            t_stat, p_value = stats.ttest_ind(parlant_latencies, langgraph_latencies)
            lines.append(f"\nIndependent t-test:")
            lines.append(f"  t-statistic: {t_stat:.4f}")
            lines.append(f"  p-value:     {p_value:.4f}")
            test_used = "t-test"
        else:
            u_stat, p_value = stats.mannwhitneyu(parlant_latencies, langgraph_latencies, alternative='two-sided')
            lines.append(f"\nMann-Whitney U test (non-parametric):")
            lines.append(f"  U-statistic: {u_stat:.4f}")
            lines.append(f"  p-value:     {p_value:.4f}")
            test_used = "Mann-Whitney U"
        
        # Significance interpretation
        if p_value < 0.001:
            significance = "highly significant (p < 0.001)"
        elif p_value < 0.01:
            significance = "very significant (p < 0.01)"
        elif p_value < 0.05:
            significance = "significant (p < 0.05)"
        else:
            significance = "not significant (p >= 0.05)"
        
        lines.append(f"  Result:      {significance}")
    else:
        lines.append("\n(scipy not available - skipping statistical tests)")
        test_used = "N/A"
        significance = "N/A"
    
    # Effect size (Cohen's d) - can compute without scipy
    lines.append("\nEffect Size (Cohen's d):")
    
    if parlant_latencies and langgraph_latencies:
        parlant_mean = statistics.mean(parlant_latencies)
        langgraph_mean = statistics.mean(langgraph_latencies)
        parlant_std = statistics.stdev(parlant_latencies) if len(parlant_latencies) > 1 else 0
        langgraph_std = statistics.stdev(langgraph_latencies) if len(langgraph_latencies) > 1 else 0
        
        n1, n2 = len(parlant_latencies), len(langgraph_latencies)
        pooled_std = math.sqrt(
            ((n1 - 1) * parlant_std**2 + (n2 - 1) * langgraph_std**2) / (n1 + n2 - 2)
        ) if (n1 + n2 > 2) else 1
        
        cohens_d = (parlant_mean - langgraph_mean) / pooled_std if pooled_std > 0 else 0
        
        if abs(cohens_d) < 0.2:
            effect_interpretation = "negligible"
        elif abs(cohens_d) < 0.5:
            effect_interpretation = "small"
        elif abs(cohens_d) < 0.8:
            effect_interpretation = "medium"
        else:
            effect_interpretation = "large"
        
        lines.append(f"  Cohen's d:   {cohens_d:.4f} ({effect_interpretation} effect)")
        
        # Comparison summary
        lines.append("\n" + "=" * 70)
        lines.append("SUMMARY")
        lines.append("-" * 70)
        
        mean_diff = parlant_mean - langgraph_mean
        pct_diff = (mean_diff / langgraph_mean) * 100 if langgraph_mean > 0 else 0
        
        lines.append(f"\nMean Difference: {mean_diff:+.2f} ms ({pct_diff:+.1f}%)")
        
        if mean_diff > 0:
            lines.append(f"LangGraph is {abs(pct_diff):.1f}% faster on average")
        elif mean_diff < 0:
            lines.append(f"Parlant is {abs(pct_diff):.1f}% faster on average")
        else:
            lines.append("Both frameworks have identical mean latency")
        
        lines.append(f"\nStatistical test used: {test_used}")
        lines.append(f"Statistical significance: {significance}")
        lines.append(f"Practical significance: {effect_interpretation} effect (|d| = {abs(cohens_d):.2f})")
    
    lines.append("\n" + "=" * 70)
    
    # Write to file
    output = "\n".join(lines)
    with open(output_path, 'w') as f:
        f.write(output)
    
    print(f"Statistical summary saved to {output_path}")
    
    return output


def main():
    """Main entry point for visualization."""
    parser = argparse.ArgumentParser(
        description="Generate visualizations from experiment results"
    )
    parser.add_argument(
        "--input", type=str, default="results/raw_results.json",
        help="Input file (JSON or CSV)"
    )
    parser.add_argument(
        "--output", type=str, default="results",
        help="Output directory for visualizations"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Show plots interactively instead of saving"
    )
    parser.add_argument(
        "--stats-only", action="store_true",
        help="Generate text statistics only (no plots)"
    )
    
    args = parser.parse_args()
    
    # Check dependencies (unless stats-only mode)
    if not args.stats_only and not check_dependencies():
        print("\nUse --stats-only to generate text statistics without plotting.")
        sys.exit(1)
    
    # Check input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        print("Run the experiment first: python3 runner.py --mock")
        sys.exit(1)
    
    # Load data
    print(f"Loading results from {args.input}...")
    df = load_results(args.input)
    print(f"Loaded {len(df)} measurements")
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Generate visualizations (if dependencies available)
    if not args.stats_only and check_dependencies():
        viz_path = os.path.join(args.output, "latency_comparison.png")
        generate_visualizations(df, viz_path)
    
    # Generate statistical summary
    stats_path = os.path.join(args.output, "summary_stats.txt")
    summary = generate_statistical_summary(df, stats_path)
    
    # Print summary to console
    print("\n" + summary)
    
    if not args.stats_only and args.show and plt:
        plt.show()


if __name__ == "__main__":
    main()
