"""
demo.py - Demonstration of AI Agent Marketplace
Run local LLM models and compare their performance
"""

from marketplace import AgentMarketplace
import json


def main():
    print("=" * 60)
    print("AI Agent Marketplace - Local LLM Benchmarking")
    print("=" * 60)
    print()
    
    mp = AgentMarketplace()
    
    # Test queries
    test_queries = [
        "What is machine learning?",
        "Explain quantum computing in simple terms",
        "How does photosynthesis work?"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📝 Query {i}: {query}")
        print("-" * 60)
        
        result = mp.submit_query(query)
        best = result["best"]
        all_results = result["all_results"]
        
        print(f"\n✅ Best Model: {best['model'].upper()}")
        print(f"   Score: {best['score']:.4f}")
        print(f"   Latency: {best['latency']:.2f}ms")
        print(f"   Tokens: {best['tokens']}")
        print(f"\n📄 Response: {best['response'][:200]}...")
        
        print(f"\n📊 All Model Scores:")
        for r in sorted(all_results, key=lambda x: x["score"], reverse=True):
            status = "⭐" if r["model"] == best["model"] else "  "
            print(f"   {status} {r['model']:12} | Score: {r['score']:.4f} | "
                  f"Latency: {r['latency']:6.2f}ms | Tokens: {r['tokens']:4}")
    
    print("\n" + "=" * 60)
    print("Benchmark Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
