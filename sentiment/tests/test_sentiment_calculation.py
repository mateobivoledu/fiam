#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnostic tool to verify sentiment score calculation is working correctly
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from core import config
from core.model import load_model_and_tokenizer, check_gpu
from core.sentiment_analyzer import SentimentAnalyzer


# Test cases with clear sentiment
TEST_CASES = {
    "clearly_positive": {
        "rf": "The company has successfully eliminated all major risk factors through strategic initiatives. "
              "Our robust financial position and record profitability provide strong protection.",
        "mgmt": "Revenue surged 45% year-over-year, significantly exceeding expectations. "
                "Operating margins expanded to a record 40%, reflecting exceptional operational efficiency. "
                "We are thrilled with our outstanding performance and confident in continued strong growth.",
        "expected": "positive (p > n)"
    },
    "clearly_negative": {
        "rf": "The company faces severe financial distress and mounting legal liabilities. "
              "Significant debt obligations may lead to default. Competition is crushing market share.",
        "mgmt": "Revenue collapsed 35% as customer demand evaporated. Operating losses widened substantially. "
                "We face material uncertainties and significant going concern risks. The outlook is dire.",
        "expected": "negative (n > p)"
    },
    "neutral": {
        "rf": "The company is subject to standard business risks including market conditions and competition. "
              "We maintain appropriate insurance coverage and follow industry practices.",
        "mgmt": "Revenue was flat compared to prior period. Operating metrics remained stable. "
                "We continue to execute on our business plan as expected.",
        "expected": "neutral (|p-n| small)"
    }
}


def verify_token_ids(tokenizer, token_ids):
    """
    Verify that token IDs for p, n, z are correct
    """
    print("\n" + "="*80)
    print("STEP 1: VERIFY TOKEN IDS")
    print("="*80)
    
    print("\nToken ID Verification:")
    print("-" * 80)
    
    # Check each token
    for letter in ['p', 'n', 'z']:
        token_id = token_ids[letter]
        
        # Method 1: Encode the letter
        encoded = tokenizer.encode(letter, add_special_tokens=False)
        
        # Method 2: Decode the token ID back
        decoded = tokenizer.decode([token_id])
        
        # Method 3: Get the token string
        token_str = tokenizer.convert_ids_to_tokens([token_id])[0]
        
        print(f"\nLetter '{letter}':")
        print(f"  Token ID from encode: {encoded}")
        print(f"  Token ID in use: {token_id}")
        print(f"  Decoded back: '{decoded}'")
        print(f"  Token string: '{token_str}'")
        
        # Check if they match
        if token_id == encoded[0]:
            print(f"   Token ID is CORRECT")
        else:
            print(f"   WARNING: Token ID mismatch!")
            print(f"     Expected: {encoded[0]}, Got: {token_id}")
            return False
    
    return True


def test_single_inference(model, tokenizer, token_ids, text, label):
    """
    Test a single inference and show detailed output
    """
    print("\n" + "="*80)
    print(f"TESTING: {label}")
    print("="*80)
    
    # Create prompt
    prompt = (
        "Analyze the sentiment of the following financial filing excerpt.\n"
        "Respond with ONLY ONE letter:\n"
        "- 'p' for positive sentiment\n"
        "- 'n' for negative sentiment\n"
        "- 'z' for neutral sentiment\n\n"
        "Filing text:\n" + text[:500] + "\n\nSentiment:"
    )
    
    print(f"\nPrompt (first 200 chars):\n{prompt[:200]}...")
    
    # Tokenize
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True, 
        max_length=config.MAX_CHUNK_TOKENS,
        padding=True
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    print(f"\nInput shape: {inputs['input_ids'].shape}")
    print(f"Number of tokens: {inputs['input_ids'].shape[1]}")
    
    # Run inference
    with torch.no_grad():
        outputs = model(**inputs, use_cache=False)
        last_logits = outputs.logits[:, -1, :].squeeze(0)
    
    print(f"\nLogits shape: {last_logits.shape}")
    print(f"Vocab size: {last_logits.shape[0]}")
    
    # Get logits for p, n, z
    logit_p = last_logits[token_ids['p']].item()
    logit_n = last_logits[token_ids['n']].item()
    logit_z = last_logits[token_ids['z']].item()
    
    print("\n" + "-"*80)
    print("RAW LOGITS:")
    print("-"*80)
    print(f"  p (positive): {logit_p:.6f}")
    print(f"  n (negative): {logit_n:.6f}")
    print(f"  z (neutral):  {logit_z:.6f}")
    
    # Calculate probabilities
    logits_pnz = torch.tensor([logit_p, logit_n, logit_z])
    probs_pnz = torch.softmax(logits_pnz, dim=0).tolist()
    
    prob_p, prob_n, prob_z = probs_pnz
    
    print("\n" + "-"*80)
    print("PROBABILITIES (after softmax):")
    print("-"*80)
    print(f"  p (positive): {prob_p:.6f} ({prob_p*100:.2f}%)")
    print(f"  n (negative): {prob_n:.6f} ({prob_n*100:.2f}%)")
    print(f"  z (neutral):  {prob_z:.6f} ({prob_z*100:.2f}%)")
    print(f"  Sum: {prob_p + prob_n + prob_z:.6f} (should be 1.0)")
    
    # Calculate sentiment score
    sentiment_score = prob_p - prob_n
    
    print("\n" + "-"*80)
    print("SENTIMENT SCORE:")
    print("-"*80)
    print(f"  Score: {sentiment_score:.6f}")
    print(f"  Interpretation: ", end="")
    
    if sentiment_score > 0.1:
        print("POSITIVE ")
    elif sentiment_score < -0.1:
        print("NEGATIVE ")
    else:
        print("NEUTRAL ")
    
    # Show top predictions
    print("\n" + "-"*80)
    print("TOP 10 PREDICTED TOKENS (for comparison):")
    print("-"*80)
    
    top_k = 10
    top_logits, top_indices = torch.topk(last_logits, top_k)
    
    for i, (logit, idx) in enumerate(zip(top_logits, top_indices)):
        token = tokenizer.decode([idx.item()])
        token_str = tokenizer.convert_ids_to_tokens([idx.item()])[0]
        print(f"  {i+1}. Token: '{token}' ('{token_str}') - Logit: {logit:.4f}")
    
    # Check if p, n, or z are in top predictions
    print("\n" + "-"*80)
    print("CHECKING IF p/n/z ARE IN TOP PREDICTIONS:")
    print("-"*80)
    
    for letter in ['p', 'n', 'z']:
        token_id = token_ids[letter]
        # Find rank
        sorted_indices = torch.argsort(last_logits, descending=True)
        rank = (sorted_indices == token_id).nonzero(as_tuple=True)[0].item() + 1
        print(f"  '{letter}' rank: {rank} / {len(last_logits)}")
        
        if rank > 1000:
            print(f"    WARNING:  WARNING: '{letter}' is ranked very low! Model may not be responding correctly.")
    
    return sentiment_score, prob_p, prob_n, prob_z


def test_all_cases(model, tokenizer, token_ids):
    """
    Test all test cases and summarize results
    """
    print("\n" + "="*80)
    print("TESTING ALL CASES")
    print("="*80)
    
    results = []
    
    for case_name, case_data in TEST_CASES.items():
        print(f"\n{'='*80}")
        print(f"TEST CASE: {case_name}")
        print(f"Expected: {case_data['expected']}")
        print(f"{'='*80}")
        
        combined_text = f"Risk Factors: {case_data['rf']}\n\nManagement Discussion: {case_data['mgmt']}"
        
        score, prob_p, prob_n, prob_z = test_single_inference(
            model, tokenizer, token_ids, combined_text, case_name
        )
        
        results.append({
            'case': case_name,
            'expected': case_data['expected'],
            'score': score,
            'prob_p': prob_p,
            'prob_n': prob_n,
            'prob_z': prob_z
        })
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY OF ALL TESTS")
    print("="*80)
    
    print(f"\n{'Case':<20} {'Expected':<20} {'Score':>10} {'P':>8} {'N':>8} {'Z':>8} {'Result':<15}")
    print("-"*80)
    
    for r in results:
        result_str = ""
        if "positive" in r['expected'] and r['score'] > 0.05:
            result_str = " CORRECT"
        elif "negative" in r['expected'] and r['score'] < -0.05:
            result_str = " CORRECT"
        elif "neutral" in r['expected'] and abs(r['score']) < 0.1:
            result_str = " CORRECT"
        else:
            result_str = " WRONG"
        
        print(f"{r['case']:<20} {r['expected']:<20} {r['score']:>10.4f} "
              f"{r['prob_p']:>8.4f} {r['prob_n']:>8.4f} {r['prob_z']:>8.4f} {result_str:<15}")
    
    # Diagnosis
    print("\n" + "="*80)
    print("DIAGNOSIS")
    print("="*80)
    
    # Check if all scores are near zero
    all_near_zero = all(abs(r['score']) < 0.05 for r in results)
    all_neutral_high = all(r['prob_z'] > 0.5 for r in results)
    
    if all_near_zero:
        print("\nWARNING:  WARNING: All sentiment scores are near zero!")
        print("\nPossible causes:")
        print("  1. Model is predicting 'z' (neutral) for everything")
        print("  2. Token IDs for 'p' and 'n' are incorrect")
        print("  3. Prompt format doesn't match model's training")
        print("  4. Model isn't instruction-tuned for this task")
        
        if all_neutral_high:
            print("\n CONFIRMED: Model is strongly predicting 'z' (neutral) for all inputs")
            print("\nRECOMMENDATIONS:")
            print("  1. Try a different prompt format")
            print("  2. Use a model specifically fine-tuned for sentiment analysis")
            print("  3. Consider using FinBERT or other financial sentiment models")
    else:
        correct_count = sum(1 for r in results if "" in str(r))
        print(f"\n Sentiment detection is working! {correct_count}/{len(results)} test cases correct")
        
        if correct_count < len(results):
            print("\nWARNING:  Some test cases failed. Model may need:")
            print("  - Better prompt engineering")
            print("  - Fine-tuning on financial sentiment")
            print("  - Different classification approach")


def main():
    """Main diagnostic function"""
    print("="*80)
    print("SENTIMENT CALCULATION DIAGNOSTIC TOOL")
    print("="*80)
    print("\nThis tool will verify that sentiment scores are being calculated correctly.")
    print("It tests the model on clear positive, negative, and neutral examples.")
    
    # Check GPU
    check_gpu()
    print()
    
    # Load model
    print("Loading model...")
    model, tokenizer, token_ids = load_model_and_tokenizer()
    print()
    
    # Step 1: Verify token IDs
    tokens_ok = verify_token_ids(tokenizer, token_ids)
    
    if not tokens_ok:
        print("\n CRITICAL ERROR: Token IDs are incorrect!")
        print("   The model may be using a different tokenizer than expected.")
        return
    
    # Step 2: Test inference on clear examples
    test_all_cases(model, tokenizer, token_ids)
    
    print("\n" + "="*80)
    print("DIAGNOSTIC COMPLETE")
    print("="*80)
    print("\nIf you see issues above, consider:")
    print("1. Using a different model (try FinBERT or another sentiment model)")
    print("2. Modifying the prompt format")
    print("3. Using a classification-based approach instead of logit extraction")


if __name__ == "__main__":
    main()


