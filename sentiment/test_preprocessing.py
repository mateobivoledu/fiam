#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to demonstrate text preprocessing and token reduction
"""
from core.text_preprocessor import TextPreprocessor


def main():
    """Test the preprocessor with various examples"""
    
    # Sample financial text (typical SEC filing excerpt)
    sample_rf = """
    Item 1A. Risk Factors
    
    The Company is subject to various risks and uncertainties that could have a material 
    adverse effect on our business, financial condition, and results of operations. 
    The following discussion contains forward-looking statements that involve risks and 
    uncertainties. Our actual results could differ materially from those anticipated in 
    these forward-looking statements as a result of various factors.
    
    We may not be able to sustain our revenue growth rate. Our revenue growth rate has 
    varied significantly in the past and may continue to fluctuate in the future. There 
    can be no assurance that we will be able to maintain historical growth rates. See 
    Note 15 to our consolidated financial statements for additional information.
    
    Intense competition in our industry may adversely affect our business. The market 
    for our products and services is highly competitive and subject to rapid technological 
    change. We face competition from a number of companies, some of which have significantly 
    greater financial, technical, and marketing resources than we do.
    """
    
    sample_mgmt = """
    Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations
    
    The following discussion and analysis should be read in conjunction with our consolidated 
    financial statements and the related notes included elsewhere in this annual report. This 
    discussion contains forward-looking statements that involve risks and uncertainties.
    
    Overview
    
    We are a leading provider of innovative technology solutions. During fiscal year 2023, 
    our revenue increased by 15% to $500 million, compared to $435 million in the prior year. 
    This increase was primarily driven by strong demand for our cloud-based products and 
    expansion into new markets. Our operating income improved significantly, increasing from 
    $45 million to $75 million, representing a 67% improvement year-over-year.
    
    Our gross margin expanded by 200 basis points to 65%, reflecting improved operational 
    efficiency and favorable product mix. We continue to invest heavily in research and 
    development to maintain our competitive advantage.
    """
    
    # Create preprocessor
    preprocessor = TextPreprocessor(
        remove_filler_words=True,
        remove_boilerplate=True,
        min_word_length=2
    )
    
    print("=" * 80)
    print("TEXT PREPROCESSING DEMONSTRATION")
    print("=" * 80)
    
    # Test Risk Factors
    print("\n" + "" * 40)
    print("RISK FACTORS SECTION")
    print("" * 40)
    
    print("\n ORIGINAL TEXT (first 500 chars):")
    print("-" * 80)
    print(sample_rf[:500] + "...")
    
    cleaned_rf = preprocessor.clean_text(sample_rf)
    print("\n CLEANED TEXT (first 500 chars):")
    print("-" * 80)
    print(cleaned_rf[:500] + "...")
    
    stats_rf = preprocessor.estimate_token_reduction(sample_rf)
    print("\n STATISTICS:")
    print("-" * 80)
    for key, value in stats_rf.items():
        if 'pct' in key:
            print(f"  {key:25s}: {value:.1f}%")
        else:
            print(f"  {key:25s}: {value:,}")
    
    # Test Management Discussion
    print("\n" + "" * 40)
    print("MANAGEMENT DISCUSSION SECTION")
    print("" * 40)
    
    print("\n ORIGINAL TEXT (first 500 chars):")
    print("-" * 80)
    print(sample_mgmt[:500] + "...")
    
    cleaned_mgmt = preprocessor.clean_text(sample_mgmt)
    print("\n CLEANED TEXT (first 500 chars):")
    print("-" * 80)
    print(cleaned_mgmt[:500] + "...")
    
    stats_mgmt = preprocessor.estimate_token_reduction(sample_mgmt)
    print("\n STATISTICS:")
    print("-" * 80)
    for key, value in stats_mgmt.items():
        if 'pct' in key:
            print(f"  {key:25s}: {value:.1f}%")
        else:
            print(f"  {key:25s}: {value:,}")
    
    # Combined statistics
    print("\n" + "=" * 80)
    print("COMBINED DOCUMENT STATISTICS")
    print("=" * 80)
    
    combined_original = sample_rf + sample_mgmt
    combined_cleaned = cleaned_rf + cleaned_mgmt
    combined_stats = preprocessor.estimate_token_reduction(combined_original)
    
    print("\n Overall Reduction:")
    print("-" * 80)
    print(f"  Original words:    {combined_stats['original_words']:>10,}")
    print(f"  Cleaned words:     {combined_stats['cleaned_words']:>10,}")
    print(f"  Words removed:     {combined_stats['words_removed']:>10,}")
    print(f"  Reduction:         {combined_stats['word_reduction_pct']:>10.1f}%")
    print()
    print(f"  Original chars:    {combined_stats['original_chars']:>10,}")
    print(f"  Cleaned chars:     {combined_stats['cleaned_chars']:>10,}")
    print(f"  Reduction:         {combined_stats['char_reduction_pct']:>10.1f}%")
    
    # Speed improvement estimate
    print("\n ESTIMATED SPEED IMPROVEMENT:")
    print("-" * 80)
    reduction_pct = combined_stats['word_reduction_pct']
    speed_improvement = reduction_pct * 0.8  # Conservative estimate
    print(f"  Token reduction:   {reduction_pct:.1f}%")
    print(f"  Speed improvement: ~{speed_improvement:.1f}% faster")
    print(f"  Time multiplier:   ~{100/(100-speed_improvement):.2f}x faster")
    
    # Example calculation
    if reduction_pct > 0:
        original_time = 10  # hours
        new_time = original_time * (100 - speed_improvement) / 100
        print(f"\n  Example: If processing took {original_time} hours without preprocessing,")
        print(f"           it would take ~{new_time:.1f} hours with preprocessing")
        print(f"           (saves {original_time - new_time:.1f} hours!)")
    
    print("\n" + "=" * 80)
    print(" Preprocessing is ENABLED in config.py")
    print("   Set USE_PREPROCESSING = False to disable")
    print("=" * 80)


if __name__ == "__main__":
    main()
