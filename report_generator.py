"""
Benchmark Report Generator for Lab 17
Generates comparison table, memory hit rate analysis, and token budget breakdown
"""

import json
from typing import Dict, Any, List
from datetime import datetime


class BenchmarkReportGenerator:
    """Generates comprehensive benchmark reports"""
    
    def __init__(self, results_file: str = "benchmark_results.json"):
        self.results_file = results_file
        self.data = self._load_results()
    
    def _load_results(self) -> Dict[str, Any]:
        """Load benchmark results from JSON file"""
        try:
            with open(self.results_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
    
    def generate_comparison_table(self) -> str:
        """Generate comparison table between agents with and without memory"""
        stats = self.data.get("statistics", {})
        with_memory = stats.get("with_memory", {})
        without_memory = stats.get("without_memory", {})
        improvement = stats.get("improvement", {})
        
        table = []
        table.append("=" * 80)
        table.append("COMPARISON TABLE")
        table.append("=" * 80)
        table.append(f"{'Metric':<30} {'With Memory':<20} {'Without Memory':<20} {'Improvement':<15}")
        table.append("-" * 80)
        
        metrics = [
            ("Average Relevance Score", 
             f"{with_memory.get('avg_relevance', 0):.3f}",
             f"{without_memory.get('avg_relevance', 0):.3f}",
             f"{improvement.get('relevance_improvement', 0):.1f}%"),
            ("Average Tokens per Conversation",
             f"{with_memory.get('avg_tokens', 0):.1f}",
             f"{without_memory.get('avg_tokens', 0):.1f}",
             f"{improvement.get('token_efficiency', 0):.1f}%"),
            ("Context Utilization",
             f"{with_memory.get('avg_context_utilization', 0):.3f}",
             "N/A",
             "N/A"),
            ("Memory Hit Rate",
             f"{with_memory.get('avg_memory_hit_rate', 0):.3f}",
             "N/A",
             "N/A"),
            ("Total Conversations",
             str(with_memory.get('total_conversations', 0)),
             str(without_memory.get('total_conversations', 0)),
             "-")
        ]
        
        for metric, with_mem, without_mem, imp in metrics:
            table.append(f"{metric:<30} {with_mem:<20} {without_mem:<20} {imp:<15}")
        
        return "\n".join(table)
    
    def analyze_memory_hit_rate(self) -> Dict[str, Any]:
        """Analyze memory hit rate across different backends and intents"""
        detailed_results = self.data.get("detailed_results", [])
        
        memory_results = [r for r in detailed_results if r["agent_type"] == "with_memory"]
        
        backend_stats = {}
        total_turns = 0
        total_hits = 0
        
        for result in memory_results:
            for turn in result["turns"]:
                total_turns += 1
                backend = turn.get("memory_backend", "unknown")
                
                if backend not in backend_stats:
                    backend_stats[backend] = {"hits": 0, "total": 0, "relevance_scores": []}
                
                backend_stats[backend]["total"] += 1
                
                if turn.get("relevance_score", 0) > 0.5:
                    backend_stats[backend]["hits"] += 1
                    total_hits += 1
                
                backend_stats[backend]["relevance_scores"].append(turn.get("relevance_score", 0))
        
        for backend in backend_stats:
            backend_stats[backend]["hit_rate"] = (
                backend_stats[backend]["hits"] / backend_stats[backend]["total"]
                if backend_stats[backend]["total"] > 0 else 0
            )
            backend_stats[backend]["avg_relevance"] = (
                sum(backend_stats[backend]["relevance_scores"]) / len(backend_stats[backend]["relevance_scores"])
                if backend_stats[backend]["relevance_scores"] else 0
            )
        
        overall_hit_rate = total_hits / total_turns if total_turns > 0 else 0
        
        return {
            "overall_hit_rate": overall_hit_rate,
            "by_backend": backend_stats,
            "total_turns_analyzed": total_turns
        }
    
    def analyze_token_budget(self) -> Dict[str, Any]:
        """Analyze token budget breakdown and efficiency"""
        detailed_results = self.data.get("detailed_results", [])
        
        with_memory = [r for r in detailed_results if r["agent_type"] == "with_memory"]
        without_memory = [r for r in detailed_results if r["agent_type"] == "without_memory"]
        
        def token_stats(results):
            tokens = [r["total_tokens"] for r in results]
            if not tokens:
                return {"mean": 0, "median": 0, "std": 0, "min": 0, "max": 0}
            return {
                "mean": sum(tokens) / len(tokens),
                "median": sorted(tokens)[len(tokens) // 2],
                "min": min(tokens),
                "max": max(tokens)
            }
        
        with_memory_stats = token_stats(with_memory)
        without_memory_stats = token_stats(without_memory)
        
        efficiency = {
            "avg_tokens_saved": without_memory_stats["mean"] - with_memory_stats["mean"],
            "percentage_saved": (
                (without_memory_stats["mean"] - with_memory_stats["mean"]) / 
                without_memory_stats["mean"] * 100
                if without_memory_stats["mean"] > 0 else 0
            )
        }
        
        return {
            "with_memory": with_memory_stats,
            "without_memory": without_memory_stats,
            "efficiency": efficiency
        }
    
    def generate_full_report(self, output_file: str = "benchmark_report.txt") -> str:
        """Generate comprehensive text report"""
        report = []
        report.append("=" * 80)
        report.append("LAB 17 - MEMORY SYSTEM BENCHMARK REPORT")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        stats = self.data.get("statistics", {})
        improvement = stats.get("improvement", {})
        
        report.append("EXECUTIVE SUMMARY")
        report.append("-" * 80)
        report.append(f"Relevance Improvement: {improvement.get('relevance_improvement', 0):.1f}%")
        report.append(f"Token Efficiency: {improvement.get('token_efficiency', 0):.1f}%")
        report.append("")
        
        report.append(self.generate_comparison_table())
        report.append("")
        
        report.append("MEMORY HIT RATE ANALYSIS")
        report.append("-" * 80)
        hit_rate_analysis = self.analyze_memory_hit_rate()
        report.append(f"Overall Memory Hit Rate: {hit_rate_analysis['overall_hit_rate']:.3f}")
        report.append(f"Total Turns Analyzed: {hit_rate_analysis['total_turns_analyzed']}")
        report.append("")
        report.append("By Backend:")
        for backend, stat in hit_rate_analysis["by_backend"].items():
            report.append(f"  {backend}:")
            report.append(f"    Hit Rate: {stat['hit_rate']:.3f}")
            report.append(f"    Avg Relevance: {stat['avg_relevance']:.3f}")
            report.append(f"    Total Turns: {stat['total']}")
        report.append("")
        
        report.append("TOKEN BUDGET BREAKDOWN")
        report.append("-" * 80)
        token_analysis = self.analyze_token_budget()
        report.append("With Memory:")
        for key, value in token_analysis["with_memory"].items():
            report.append(f"  {key}: {value:.2f}")
        report.append("")
        report.append("Without Memory:")
        for key, value in token_analysis["without_memory"].items():
            report.append(f"  {key}: {value:.2f}")
        report.append("")
        report.append("Efficiency:")
        report.append(f"  Avg Tokens Saved: {token_analysis['efficiency']['avg_tokens_saved']:.2f}")
        report.append(f"  Percentage Saved: {token_analysis['efficiency']['percentage_saved']:.2f}%")
        report.append("")
        
        report.append("PER-CONVERSATION ANALYSIS")
        report.append("-" * 80)
        detailed_results = self.data.get("detailed_results", [])
        for result in detailed_results:
            report.append(f"Conversation {result['conversation_id']} ({result['agent_type']}):")
            report.append(f"  Total Tokens: {result['total_tokens']}")
            report.append(f"  Avg Relevance: {result['avg_relevance']:.3f}")
            if result['agent_type'] == 'with_memory':
                report.append(f"  Context Utilization: {result['context_utilization']:.3f}")
                report.append(f"  Memory Hit Rate: {result['memory_hit_rate']:.3f}")
            report.append("")
        
        report.append("CONCLUSIONS")
        report.append("-" * 80)
        if improvement.get("relevance_improvement", 0) > 0:
            report.append("✓ Memory system improves response relevance")
        if improvement.get("token_efficiency", 0) > 0:
            report.append("✓ Memory system improves token efficiency")
        if hit_rate_analysis["overall_hit_rate"] > 0.5:
            report.append("✓ Memory hit rate is satisfactory")
        else:
            report.append("⚠ Memory hit rate needs improvement")
        report.append("")
        
        report.append("=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"Full report saved to {output_file}")
        return report_text


def generate_report(results_file: str = "benchmark_results.json", 
                   output_dir: str = "./reports") -> None:
    """Generate all benchmark reports"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    generator = BenchmarkReportGenerator(results_file)
    generator.generate_full_report(f"{output_dir}/benchmark_report.txt")
    
    print(f"\nAll reports generated in {output_dir}/")
