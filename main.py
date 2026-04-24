"""
Main Entry Point for Lab 17 - Memory System with Real OpenAI API
Run this file to execute the complete benchmark using real LLM
"""

from benchmark import run_benchmark
from report_generator import generate_report


def main():
    """Main function to run the complete Lab 17 benchmark with real LLM"""
    print("=" * 80)
    print("LAB 17 - MEMORY SYSTEM BENCHMARK (WITH REAL OPENAI API)")
    print("=" * 80)
    print()
    
    # Step 1: Run benchmark with real LLM
    print("Step 1: Running benchmark system with real OpenAI API...")
    print("-" * 80)
    stats = run_benchmark(num_conversations=10, turns_per_conversation=5)
    
    print("\n" + "=" * 80)
    print("BENCHMARK STATISTICS")
    print("=" * 80)
    print(f"Relevance Improvement: {stats['improvement']['relevance_improvement']:.1f}%")
    print(f"Token Efficiency: {stats['improvement']['token_efficiency']:.1f}%")
    print()
    
    # Step 2: Generate reports
    print("Step 2: Generating benchmark reports...")
    print("-" * 80)
    generate_report(results_file="benchmark_results.json", output_dir="./reports")
    
    print("\n" + "=" * 80)
    print("LAB 17 COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - benchmark_results.json (raw benchmark data)")
    print("  - reports/benchmark_report.txt (comprehensive text report)")
    print("\nNote: This version uses real OpenAI API for responses")


if __name__ == "__main__":
    main()
