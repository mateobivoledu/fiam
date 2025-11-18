#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test and compare different models on sample financial text
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
import gc
from core import config
from core.model import load_model_and_tokenizer, check_gpu
from core.sentiment_analyzer import SentimentAnalyzer


# Sample financial texts for testing
SAMPLE_TEXTS = {
    "positive": (
        "Risk Factors: The company has successfully mitigated supply chain risks through strategic partnerships. "
        "Our strong balance sheet and record cash reserves position us well for future growth opportunities. "
        "We have exceeded analyst expectations and increased market share in key segments.",
        "Management Discussion: Revenue increased 25% year-over-year, driven by strong demand across all product lines. "
        "Operating margins expanded to 35%, reflecting operational efficiency improvements. "
        "We are confident in our ability to maintain this growth trajectory."
    ),
    "negative": (
        "Risk Factors: The company faces significant headwinds from regulatory challenges and increased competition. "
        "Supply chain disruptions have led to inventory shortages and delayed shipments. "
        "We have experienced material adverse impacts on our business operations and may face additional losses.",
        "Management Discussion: Revenue declined 15% year-over-year as market conditions deteriorated. "
        "Operating margins compressed due to rising costs and pricing pressure. "
        "We expect continued challenges in the near term and have revised guidance downward."
    ),
    "neutral": (
        "Risk Factors: The company is subject to various risks related to market conditions, competition, and regulatory requirements. "
        "We maintain standard insurance coverage and follow industry best practices. "
        "Economic conditions may impact our results of operations.",
        "Management Discussion: Revenue was relatively flat compared to the prior year. "
        "Operating expenses increased in line with expectations. "
        "We continue to execute on our strategic plan and evaluate opportunities for improvement."
    )
}


def test_model(model_name, sample_name="positive"):
    """
    Test a single model on sample text
    
    Args:
        model_name: HuggingFace model name
        sample_name: Which sample to use ("positive", "negative", or "neutral")
    
    Returns:
        dict: Results including sentiment scores and processing time
    """
    print("\n" + "=" * 80)
    print(f"Testing Model: {model_name}")
    print(f"Sample: {sample_name}")
    print("=" * 80)
    
    # Update config
    original_model = config.MODEL_NAME
    config.MODEL_NAME = model_name
    
    try:
        # Load model
        print("\nLoading model...")
        model, tokenizer, token_ids = load_model_and_tokenizer()
        
        # Create analyzer
        analyzer = SentimentAnalyzer(model, tokenizer, token_ids, use_preprocessing=False)
        
        # Get sample text
        rf_text, mgmt_text = SAMPLE_TEXTS[sample_name]
        
        # Process
        print("\nProcessing text...")
        import time
        start_time = time.time()
        
        prob_p, prob_n, prob_z, num_chunks = analyzer.process_document(rf_text, mgmt_text)
        sentiment_score = prob_p - prob_n
        
        elapsed_time = time.time() - start_time
        
        # Results
        results = {
            'model': model_name,
            'sample': sample_name,
            'sentiment_score': sentiment_score,
            'prob_positive': prob_p,
            'prob_negative': prob_n,
            'prob_neutral': prob_z,
            'num_chunks': num_chunks,
            'processing_time': elapsed_time
        }
        
        print("\n" + "-" * 80)
        print("RESULTS:")
        print("-" * 80)
        print(f"Sentiment Score: {sentiment_score:.4f}")
        print(f"  Positive Probability: {prob_p:.4f}")
        print(f"  Negative Probability: {prob_n:.4f}")
        print(f"  Neutral Probability:  {prob_z:.4f}")
        print(f"Chunks Processed: {num_chunks}")
        print(f"Processing Time: {elapsed_time:.2f} seconds")
        
        # Interpretation
        if sentiment_score > 0.1:
            interpretation = "POSITIVE "
        elif sentiment_score < -0.1:
            interpretation = "NEGATIVE "
        else:
            interpretation = "NEUTRAL "
        print(f"\nInterpretation: {interpretation}")
        
        # Cleanup
        del model, tokenizer, analyzer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return results
    
    except Exception as e:
        print(f"\n Error testing model: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    finally:
        # Restore original config
        config.MODEL_NAME = original_model


def compare_models(models_to_test, sample_name="positive"):
    """
    Compare multiple models on the same sample text
    
    Args:
        models_to_test: List of model names
        sample_name: Which sample to use
    
    Returns:
        pd.DataFrame: Comparison results
    """
    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    print(f"Testing {len(models_to_test)} models on '{sample_name}' sample")
    
    results = []
    for model_name in models_to_test:
        result = test_model(model_name, sample_name)
        if result:
            results.append(result)
        
        # Small delay between models
        import time
        time.sleep(2)
    
    if not results:
        print("\n No successful results")
        return None
    
    # Create comparison dataframe
    df = pd.DataFrame(results)
    
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)
    print(df[['model', 'sentiment_score', 'prob_positive', 'prob_negative', 'prob_neutral', 'processing_time']])
    
    return df


def main():
    """Main test function"""
    print("=" * 80)
    print("Model Testing Tool")
    print("=" * 80)
    
    # Check GPU
    check_gpu()
    print()
    
    # Models to test
    models = [
        "mistralai/Mistral-7B-Instruct-v0.3",  # Current default
        # Add FinGPT models when ready:
        # "AI4Finance/fingpt-sentiment_llama2-7b_lora",
        # "oliverwang15/FinGPT_v33_ChatGLM2_Sentiment_Instruction_LoRA_FT",
    ]
    
    # Test on all three sample types
    print("\n Testing all models on all sample types...")
    
    all_results = []
    for sample_type in ["positive", "negative", "neutral"]:
        print(f"\n{'='*80}")
        print(f"TESTING SAMPLE TYPE: {sample_type.upper()}")
        print(f"{'='*80}")
        
        for model_name in models:
            result = test_model(model_name, sample_type)
            if result:
                all_results.append(result)
    
    # Final summary
    if all_results:
        df_all = pd.DataFrame(all_results)
        
        print("\n" + "=" * 80)
        print("FINAL SUMMARY - ALL TESTS")
        print("=" * 80)
        
        # Group by model and sample type
        summary = df_all.groupby(['model', 'sample']).agg({
            'sentiment_score': 'mean',
            'processing_time': 'mean'
        }).reset_index()
        
        print(summary)
        
        # Save results
        df_all.to_csv("model_comparison_results.csv", index=False)
        print("\n Results saved to: model_comparison_results.csv")
        
        # Expected vs actual
        print("\n" + "=" * 80)
        print("ACCURACY CHECK")
        print("=" * 80)
        
        for _, row in df_all.iterrows():
            model = row['model'].split('/')[-1][:20]  # Shorten name
            sample = row['sample']
            score = row['sentiment_score']
            
            # Check if sentiment matches expectation
            if sample == "positive" and score > 0.05:
                status = " Correct"
            elif sample == "negative" and score < -0.05:
                status = " Correct"
            elif sample == "neutral" and abs(score) <= 0.05:
                status = " Correct"
            else:
                status = " Incorrect"
            
            print(f"{model:20} | {sample:8} | Score: {score:7.4f} | {status}")


if __name__ == "__main__":
    main()


