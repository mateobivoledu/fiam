"""
SEC Filing Sentiment Analysis using OpenRouter API

This script processes SEC 10-Q and 10-K filings from a pickle file,
analyzes sentiment using an LLM via OpenRouter API, and outputs
sentiment scores based on logprobs.

Usage:
    python sentiment_analysis_openrouter.py --api-key YOUR_KEY --input 2022.zip
    
Requirements:
    pip install openai pandas tqdm
"""

import pandas as pd
import zipfile
import numpy as np
from tqdm.auto import tqdm
import time
import os
import argparse
from openai import OpenAI
import matplotlib.pyplot as plt


class SentimentAnalyzer:
    """Analyzes sentiment of SEC filings using OpenRouter API."""
    
    def __init__(self, api_key, model_name="mistralai/mistral-small-3.2-24b-instruct:free",
                 max_chunk_tokens=30000, chunk_overlap=500, requests_per_minute=20):
        """
        Initialize the sentiment analyzer.
        
        Args:
            api_key: OpenRouter API key
            model_name: Model to use on OpenRouter
            max_chunk_tokens: Maximum tokens per chunk
            chunk_overlap: Token overlap between chunks
            requests_per_minute: Rate limit for API requests
        """
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        self.model_name = model_name
        self.max_chunk_tokens = max_chunk_tokens
        self.chunk_overlap = chunk_overlap
        self.delay_between_requests = 60.0 / requests_per_minute
        
        print(f" Initialized with model: {model_name}")
        print(f"⏱  Rate limit: {requests_per_minute} requests/minute")
    
    @staticmethod
    def estimate_tokens(text):
        """Rough token estimation (1 token ≈ 4 characters)."""
        return len(text) // 4
    
    def chunk_text(self, text):
        """Split text into overlapping chunks."""
        max_chars = self.max_chunk_tokens * 4
        overlap_chars = self.chunk_overlap * 4
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + max_chars, len(text))
            chunks.append(text[start:end])
            
            if end >= len(text):
                break
            start = end - overlap_chars
        
        return chunks
    
    def get_sentiment_logprobs(self, text_chunk, max_retries=3):
        """
        Get sentiment logprobs for a chunk using OpenRouter API.
        
        Returns:
            Tuple of (prob_p, prob_n, prob_z)
        """
        for attempt in range(max_retries):
            try:
                prompt = f"""Analyze the sentiment of the following financial filing excerpt. 
Respond with ONLY ONE letter:
- 'p' for positive sentiment
- 'n' for negative sentiment
- 'z' for neutral sentiment

Filing text:
{text_chunk}

Sentiment:"""
                
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1,
                    temperature=0,
                    logprobs=True,
                    top_logprobs=20,
                )
                
                # Extract logprobs
                if not response.choices[0].logprobs or not response.choices[0].logprobs.content:
                    # Fallback to simple classification
                    letter = response.choices[0].message.content.strip().lower()
                    if letter == 'p':
                        return 1.0, 0.0, 0.0
                    elif letter == 'n':
                        return 0.0, 1.0, 0.0
                    else:
                        return 0.0, 0.0, 1.0
                
                token_logprobs = response.choices[0].logprobs.content[0].top_logprobs
                
                # Extract logprobs for p, n, z
                logprob_p = -100.0
                logprob_n = -100.0
                logprob_z = -100.0
                
                for token_info in token_logprobs:
                    token = token_info.token.strip().lower()
                    if token == 'p':
                        logprob_p = token_info.logprob
                    elif token == 'n':
                        logprob_n = token_info.logprob
                    elif token == 'z':
                        logprob_z = token_info.logprob
                
                # Convert to probabilities
                prob_p = np.exp(logprob_p)
                prob_n = np.exp(logprob_n)
                prob_z = np.exp(logprob_z)
                
                # Normalize
                total = prob_p + prob_n + prob_z
                if total > 0:
                    return prob_p / total, prob_n / total, prob_z / total
                else:
                    return 1.0/3, 1.0/3, 1.0/3
                    
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"  WARNING: Retry {attempt + 1}/{max_retries}: {e}")
                    time.sleep(2 ** attempt)
                    continue
                else:
                    raise
        
        raise RuntimeError("Failed after all retries")
    
    def process_document(self, rf_text, mgmt_text):
        """
        Process a full document by chunking and aggregating sentiment.
        
        Returns:
            Tuple of (avg_prob_p, avg_prob_n, avg_prob_z, num_chunks)
        """
        full_text = f"Risk Factors:\n{rf_text}\n\nManagement Discussion:\n{mgmt_text}"
        chunks = self.chunk_text(full_text)
        
        all_probs_p = []
        all_probs_n = []
        all_probs_z = []
        
        for i, chunk in enumerate(chunks):
            try:
                prob_p, prob_n, prob_z = self.get_sentiment_logprobs(chunk)
                all_probs_p.append(prob_p)
                all_probs_n.append(prob_n)
                all_probs_z.append(prob_z)
                
                # Rate limiting
                if i < len(chunks) - 1:
                    time.sleep(self.delay_between_requests)
                    
            except Exception as e:
                print(f"  Warning: Chunk {i+1}/{len(chunks)}: {e}")
                continue
        
        if len(all_probs_p) == 0:
            return 0.0, 0.0, 0.0, 0
        
        return np.mean(all_probs_p), np.mean(all_probs_n), np.mean(all_probs_z), len(chunks)


def load_data(zip_path, sample_size=None):
    """Load SEC filing data from ZIP file."""
    print(f"Loading data from {zip_path}...")
    
    with zipfile.ZipFile(zip_path, 'r') as zf:
        with zf.open('text_us_2022.pkl', 'r') as f:
            df = pd.read_pickle(f)
    
    print(f" Loaded {len(df)} rows")
    
    if sample_size:
        df = df.head(sample_size)
        print(f" Using sample of {len(df)} rows")
    
    return df


def process_filings(analyzer, df, output_file="sentiment_scores.csv", save_every=50):
    """Process all filings and save results."""
    results = []
    errors = []
    start_time = time.time()
    
    print(f"\n Processing {len(df)} documents...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        try:
            # Extract fields
            date = row['date']
            file_type = row['file_type']
            gvkey = row['gvkey']
            rf_text = str(row['rf']) if pd.notna(row['rf']) else ""
            mgmt_text = str(row['mgmt']) if pd.notna(row['mgmt']) else ""
            
            # Skip empty
            if not rf_text and not mgmt_text:
                continue
            
            # Process
            prob_p, prob_n, prob_z, num_chunks = analyzer.process_document(rf_text, mgmt_text)
            sentiment_score = prob_p - prob_n
            
            results.append({
                'date': date,
                'file_type': file_type,
                'gvkey': gvkey,
                'sentiment_score': sentiment_score,
                'prob_p': prob_p,
                'prob_n': prob_n,
                'prob_z': prob_z,
                'num_chunks': num_chunks
            })
            
            # Save intermediate results
            if len(results) % save_every == 0:
                temp_df = pd.DataFrame(results)
                temp_df.to_csv(f"temp_{output_file}", index=False)
                elapsed = (time.time() - start_time) / 60
                print(f"\n Progress: {len(results)} docs ({elapsed:.1f} min)")
            
            # Rate limiting between documents
            time.sleep(analyzer.delay_between_requests)
            
        except Exception as e:
            errors.append({'idx': idx, 'error': str(e)})
            print(f"\n Error at row {idx}: {e}")
            continue
    
    # Create final dataframe
    results_df = pd.DataFrame(results)
    
    # Save results
    results_df.to_csv(output_file, index=False)
    print(f"\n Saved results to {output_file}")
    
    if errors:
        pd.DataFrame(errors).to_csv("processing_errors.csv", index=False)
        print(f"WARNING:  {len(errors)} errors logged to processing_errors.csv")
    
    # Summary
    total_time = (time.time() - start_time) / 60
    print(f"\n Summary:")
    print(f"   Successfully processed: {len(results_df)} documents")
    print(f"   Errors: {len(errors)}")
    print(f"   Total time: {total_time:.1f} minutes")
    print(f"   Avg time per doc: {(total_time * 60) / len(results_df):.1f} seconds")
    
    return results_df


def create_portfolio_output(results_df, output_file="portfolio_sentiment_scores.csv"):
    """Create clean output for portfolio module."""
    portfolio_df = results_df[['date', 'file_type', 'gvkey', 'sentiment_score']].copy()
    
    # Add sentiment classification
    portfolio_df['sentiment_class'] = portfolio_df['sentiment_score'].apply(
        lambda x: 'positive' if x > 0.1 else ('negative' if x < -0.1 else 'neutral')
    )
    
    portfolio_df.to_csv(output_file, index=False)
    print(f" Portfolio dataset saved to {output_file}")
    
    return portfolio_df


def visualize_results(results_df, output_file="sentiment_analysis_results.png"):
    """Create visualization of results."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Distribution
    axes[0].hist(results_df['sentiment_score'], bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Sentiment Score (P(p) - P(n))')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Sentiment Scores')
    axes[0].axvline(x=0, color='red', linestyle='--', label='Neutral')
    axes[0].legend()
    
    # By filing type
    results_df.groupby('file_type')['sentiment_score'].mean().plot(kind='bar', ax=axes[1])
    axes[1].set_xlabel('Filing Type')
    axes[1].set_ylabel('Average Sentiment Score')
    axes[1].set_title('Average Sentiment by Filing Type')
    axes[1].tick_params(axis='x', rotation=0)
    
    # Scatter
    axes[2].scatter(results_df['prob_p'], results_df['prob_n'], alpha=0.5)
    axes[2].set_xlabel('P(positive)')
    axes[2].set_ylabel('P(negative)')
    axes[2].set_title('Positive vs Negative Probabilities')
    axes[2].plot([0, 1], [0, 1], 'r--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f" Visualization saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Analyze sentiment of SEC filings using OpenRouter API')
    parser.add_argument('--api-key', required=True, help='OpenRouter API key')
    parser.add_argument('--input', required=True, help='Path to ZIP file containing text_us_2022.pkl')
    parser.add_argument('--output', default='sentiment_scores.csv', help='Output CSV file')
    parser.add_argument('--model', default='mistralai/mistral-small-3.2-24b-instruct:free', 
                        help='OpenRouter model name')
    parser.add_argument('--sample', type=int, default=None, help='Process only first N rows (for testing)')
    parser.add_argument('--chunk-tokens', type=int, default=6000, help='Max tokens per chunk')
    parser.add_argument('--chunk-overlap', type=int, default=500, help='Token overlap between chunks')
    parser.add_argument('--rate-limit', type=int, default=20, help='Requests per minute')
    parser.add_argument('--save-every', type=int, default=50, help='Save intermediate results every N docs')
    parser.add_argument('--no-viz', action='store_true', help='Skip visualization')
    
    args = parser.parse_args()
    
    print("="*70)
    print("SEC Filing Sentiment Analysis - OpenRouter API")
    print("="*70)
    
    # Initialize analyzer
    analyzer = SentimentAnalyzer(
        api_key=args.api_key,
        model_name=args.model,
        max_chunk_tokens=args.chunk_tokens,
        chunk_overlap=args.chunk_overlap,
        requests_per_minute=args.rate_limit
    )
    
    # Load data
    df = load_data(args.input, sample_size=args.sample)
    
    # Process filings
    results_df = process_filings(analyzer, df, output_file=args.output, save_every=args.save_every)
    
    # Create portfolio output
    create_portfolio_output(results_df)
    
    # Visualize
    if not args.no_viz:
        try:
            visualize_results(results_df)
        except Exception as e:
            print(f"WARNING:  Visualization failed: {e}")
    
    # Print statistics
    print("\n Sentiment Score Statistics:")
    print(results_df['sentiment_score'].describe())
    
    print("\n Processing complete!")
    print("="*70)


if __name__ == "__main__":
    main()
