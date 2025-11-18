#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark different quantization settings to compare speed
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
import gc
import time
from core import config
from core.model import load_model_and_tokenizer, check_gpu
from core.sentiment_analyzer import SentimentAnalyzer


# Sample financial text
SAMPLE_RF = """
Risk Factors: The company faces increased competition in key markets and potential 
supply chain disruptions. Regulatory changes may impact our operations. Economic 
conditions remain uncertain and could affect consumer demand. We have significant 
debt obligations that mature in the next fiscal year.
""" * 3  # Repeat to make it longer

SAMPLE_MGMT = """
Management Discussion: Revenue increased 8% year-over-year, driven by strong sales 
in our core product lines. Operating margins improved to 28% from 25% in the prior 
period. We continue to invest in research and development to maintain our competitive 
position. Cash flow from operations was $450 million, up from $380 million last year.
""" * 3


def benchmark_config(use_4bit, batch_size, num_iterations=3):
    """
    Benchmark a specific configuration
    
    Args:
        use_4bit: Whether to use 4-bit quantization
        batch_size: Batch size to use
        num_iterations: Number of test iterations
    
    Returns:
        dict: Benchmark results
    """
    config_name = f"{'4bit' if use_4bit else 'bfloat16'}_batch{batch_size}"
    print("\n" + "=" * 80)
    print(f"BENCHMARKING: {config_name}")
    print("=" * 80)
    
    # Update config
    original_4bit = config.USE_4BIT
    original_batch = config.BATCH_SIZE
    
    config.USE_4BIT = use_4bit
    config.BATCH_SIZE = batch_size
    
    try:
        # Load model
        print("\nLoading model...")
        load_start = time.time()
        model, tokenizer, token_ids = load_model_and_tokenizer()
        load_time = time.time() - load_start
        
        # Create analyzer
        analyzer = SentimentAnalyzer(model, tokenizer, token_ids, use_preprocessing=False)
        
        # Warm-up run
        print("\nWarming up...")
        analyzer.process_document(SAMPLE_RF[:500], SAMPLE_MGMT[:500])
        
        # Benchmark runs
        print(f"\nRunning {num_iterations} benchmark iterations...")
        times = []
        
        for i in range(num_iterations):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start_time = time.time()
            
            prob_p, prob_n, prob_z, num_chunks = analyzer.process_document(SAMPLE_RF, SAMPLE_MGMT)
            
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            elapsed = time.time() - start_time
            times.append(elapsed)
            
            print(f"  Iteration {i+1}: {elapsed:.2f}s ({num_chunks} chunks)")
        
        # Calculate stats
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        
        # Memory usage
        if torch.cuda.is_available():
            memory_used = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
        else:
            memory_used = 0
        
        results = {
            'config': config_name,
            'use_4bit': use_4bit,
            'batch_size': batch_size,
            'avg_time': avg_time,
            'min_time': min_time,
            'max_time': max_time,
            'load_time': load_time,
            'memory_gb': memory_used,
            'chunks': num_chunks
        }
        
        print("\n" + "-" * 80)
        print("RESULTS:")
        print("-" * 80)
        print(f"Average time: {avg_time:.2f}s")
        print(f"Min time: {min_time:.2f}s")
        print(f"Max time: {max_time:.2f}s")
        print(f"Load time: {load_time:.2f}s")
        print(f"Peak memory: {memory_used:.2f} GB")
        print(f"Throughput: {num_chunks / avg_time:.2f} chunks/sec")
        
        # Cleanup
        del model, tokenizer, analyzer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        # Wait between configs
        time.sleep(5)
        
        return results
    
    except Exception as e:
        print(f"\n Error benchmarking {config_name}: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    finally:
        # Restore original config
        config.USE_4BIT = original_4bit
        config.BATCH_SIZE = original_batch


def main():
    """Run comprehensive benchmark"""
    print("=" * 80)
    print("QUANTIZATION BENCHMARK")
    print("=" * 80)
    
    # Check GPU
    check_gpu()
    print()
    
    # Configurations to test
    configs = [
        # Full precision with different batch sizes
        (False, 4, "Full precision, batch 4"),
        (False, 8, "Full precision, batch 8 (current default)"),
        (False, 16, "Full precision, batch 16 (aggressive)"),
        
        # 4-bit quantization
        (True, 4, "4-bit quantization, batch 4"),
        (True, 8, "4-bit quantization, batch 8"),
    ]
    
    print("Will test the following configurations:")
    for i, (use_4bit, batch_size, description) in enumerate(configs, 1):
        print(f"  {i}. {description}")
    
    print("\nThis will take approximately 10-15 minutes...")
    input("\nPress Enter to start benchmarking (or Ctrl+C to cancel)...")
    
    # Run benchmarks
    results = []
    for use_4bit, batch_size, description in configs:
        result = benchmark_config(use_4bit, batch_size, num_iterations=3)
        if result:
            results.append(result)
    
    # Create comparison table
    if results:
        df = pd.DataFrame(results)
        
        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY")
        print("=" * 80)
        print(df[['config', 'avg_time', 'memory_gb', 'chunks']].to_string(index=False))
        
        # Calculate relative speeds
        print("\n" + "-" * 80)
        print("RELATIVE PERFORMANCE (vs full precision batch 8):")
        print("-" * 80)
        
        baseline = df[df['config'] == 'bfloat16_batch8']['avg_time'].values[0]
        
        for _, row in df.iterrows():
            relative_speed = baseline / row['avg_time']
            speedup = (relative_speed - 1) * 100
            
            if speedup > 0:
                print(f"{row['config']:25} → {relative_speed:.2f}x ({speedup:+.1f}% faster)")
            else:
                print(f"{row['config']:25} → {relative_speed:.2f}x ({speedup:+.1f}% slower)")
        
        # Recommendations
        print("\n" + "=" * 80)
        print("RECOMMENDATIONS:")
        print("=" * 80)
        
        fastest = df.loc[df['avg_time'].idxmin()]
        most_efficient = df.loc[(df['avg_time'] / df['chunks']).idxmin()]
        
        print(f" Fastest config: {fastest['config']}")
        print(f"   - Time: {fastest['avg_time']:.2f}s")
        print(f"   - Memory: {fastest['memory_gb']:.2f} GB")
        print(f"   - Throughput: {fastest['chunks'] / fastest['avg_time']:.2f} chunks/sec")
        
        print(f"\n Best throughput: {most_efficient['config']}")
        print(f"   - Time: {most_efficient['avg_time']:.2f}s")
        print(f"   - Throughput: {most_efficient['chunks'] / most_efficient['avg_time']:.2f} chunks/sec")
        
        # Save results
        df.to_csv("benchmark_results.csv", index=False)
        print("\n Results saved to: benchmark_results.csv")
    
    else:
        print("\n No successful benchmark results")


if __name__ == "__main__":
    main()


