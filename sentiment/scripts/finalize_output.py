#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create final clean output with only required columns
"""
import pandas as pd


def create_final_output(
    input_file="sentiment_scores_training.parquet",
    output_file="final_sentiment_scores.parquet"
):
    """
    Create final output with only month_key, gvkey, sentiment_score
    
    Args:
        input_file: Input parquet file with all columns
        output_file: Output parquet file with clean columns
    """
    print(f"Loading results from {input_file}...")
    df = pd.read_parquet(input_file)
    
    print(f"Total rows: {len(df)}")
    print(f"Rows with sentiment scores: {df['sentiment_score'].notna().sum()}")
    
    # Create clean output with only required columns
    final_df = df[['month_key', 'gvkey', 'sentiment_score']].copy()
    
    # Optionally: Filter to only rows with valid sentiment scores
    # final_df = final_df[final_df['sentiment_score'].notna()]
    
    # Save
    final_df.to_parquet(output_file, index=False)
    print(f"\n Final output saved to: {output_file}")
    print(f"Columns: {list(final_df.columns)}")
    print(f"Shape: {final_df.shape}")
    
    # Show summary
    print("\nSummary:")
    print(final_df.head(20))
    
    print("\nSentiment Score Statistics:")
    print(final_df['sentiment_score'].describe())
    
    return final_df


if __name__ == "__main__":
    create_final_output()
