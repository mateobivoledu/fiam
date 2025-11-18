# -*- coding: utf-8 -*-
"""
Text preprocessing to remove filler words and reduce token count
Optimizes text before sentiment analysis
"""
import re
from typing import Optional


# Common filler words and stop words (focused on ones that don't affect sentiment)
FILLER_WORDS = {
    # Articles
    'a', 'an', 'the',
    # Common pronouns (keep sentiment-relevant ones like 'we', 'our')
    'it', 'its', 'this', 'that', 'these', 'those',
    # Common prepositions
    'in', 'on', 'at', 'to', 'for', 'of', 'with', 'from', 'by',
    # Common conjunctions
    'and', 'or', 'but', 'as', 'if', 'when', 'while',
    # Common verbs (be careful, some affect sentiment)
    'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'has', 'have', 'had', 'do', 'does', 'did',
    # Common adverbs (neutral ones)
    'also', 'just', 'may', 'might', 'can', 'could', 'will', 'would', 'should',
}

# Words to KEEP (sentiment-relevant)
KEEP_WORDS = {
    'not', 'no', 'never', 'none', 'neither', 'nor',  # Negations
    'very', 'highly', 'extremely', 'significantly',  # Intensifiers
    'increase', 'decrease', 'improve', 'decline', 'growth', 'loss',  # Trends
    'positive', 'negative', 'strong', 'weak', 'good', 'bad',  # Sentiment
    'risk', 'opportunity', 'challenge', 'success', 'failure',  # Key concepts
    'we', 'our', 'us', 'company',  # Company references
}

# Common SEC filing boilerplate phrases to remove
BOILERPLATE_PATTERNS = [
    r'table\s+of\s+contents',
    r'item\s+\d+[a-z]?\.?\s*',
    r'page\s+\d+',
    r'see\s+note\s+\d+',
    r'incorporated\s+by\s+reference',
    r'forward[-\s]looking\s+statements?',
    r'safe\s+harbor\s+statement',
]


class TextPreprocessor:
    """Preprocessor to clean and optimize text for sentiment analysis"""
    
    def __init__(
        self,
        remove_filler_words: bool = True,
        remove_boilerplate: bool = True,
        min_word_length: int = 2,
        max_spaces: int = 2
    ):
        """
        Initialize text preprocessor
        
        Args:
            remove_filler_words: Remove common filler words
            remove_boilerplate: Remove common SEC boilerplate phrases
            min_word_length: Minimum word length to keep (1-2 recommended)
            max_spaces: Maximum consecutive spaces to allow
        """
        self.remove_filler_words = remove_filler_words
        self.remove_boilerplate = remove_boilerplate
        self.min_word_length = min_word_length
        self.max_spaces = max_spaces
        
        # Compile boilerplate patterns
        self.boilerplate_regex = [
            re.compile(pattern, re.IGNORECASE) 
            for pattern in BOILERPLATE_PATTERNS
        ]
    
    def remove_boilerplate_text(self, text: str) -> str:
        """Remove common SEC filing boilerplate"""
        if not self.remove_boilerplate:
            return text
        
        for pattern in self.boilerplate_regex:
            text = pattern.sub(' ', text)
        
        return text
    
    def remove_filler(self, text: str) -> str:
        """Remove filler words while preserving sentiment-relevant words"""
        if not self.remove_filler_words:
            return text
        
        words = text.split()
        cleaned_words = []
        
        for word in words:
            word_lower = word.lower().strip('.,;:!?"\'')
            
            # Keep if:
            # 1. In keep list (sentiment-relevant)
            # 2. Not in filler list
            # 3. Meets minimum length
            # 4. Is a number or contains numbers (often important in financial text)
            if (word_lower in KEEP_WORDS or
                word_lower not in FILLER_WORDS or
                len(word_lower) < self.min_word_length or
                any(c.isdigit() for c in word)):
                cleaned_words.append(word)
        
        return ' '.join(cleaned_words)
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace"""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def clean_text(self, text: str) -> str:
        """
        Main cleaning pipeline
        
        Args:
            text: Input text to clean
        
        Returns:
            Cleaned text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Step 1: Remove boilerplate
        text = self.remove_boilerplate_text(text)
        
        # Step 2: Remove excessive punctuation and special characters
        # Keep periods, commas, and basic punctuation for sentence structure
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\-]', ' ', text)
        
        # Step 3: Remove filler words
        text = self.remove_filler(text)
        
        # Step 4: Normalize whitespace
        text = self.normalize_whitespace(text)
        
        return text
    
    def preprocess_filing(self, rf_text: str, mgmt_text: str) -> tuple[str, str]:
        """
        Preprocess both Risk Factors and Management Discussion sections
        
        Args:
            rf_text: Risk Factors section text
            mgmt_text: Management Discussion section text
        
        Returns:
            tuple: (cleaned_rf_text, cleaned_mgmt_text)
        """
        cleaned_rf = self.clean_text(rf_text)
        cleaned_mgmt = self.clean_text(mgmt_text)
        
        return cleaned_rf, cleaned_mgmt
    
    def estimate_token_reduction(self, original_text: str) -> dict:
        """
        Estimate token reduction from preprocessing
        
        Args:
            original_text: Original text
        
        Returns:
            dict with statistics
        """
        cleaned_text = self.clean_text(original_text)
        
        orig_words = len(original_text.split())
        clean_words = len(cleaned_text.split())
        
        orig_chars = len(original_text)
        clean_chars = len(cleaned_text)
        
        return {
            'original_words': orig_words,
            'cleaned_words': clean_words,
            'words_removed': orig_words - clean_words,
            'word_reduction_pct': ((orig_words - clean_words) / orig_words * 100) if orig_words > 0 else 0,
            'original_chars': orig_chars,
            'cleaned_chars': clean_chars,
            'char_reduction_pct': ((orig_chars - clean_chars) / orig_chars * 100) if orig_chars > 0 else 0,
        }


# Quick test function
def test_preprocessor():
    """Test the preprocessor with sample text"""
    sample_text = """
    Item 1A. Risk Factors
    
    The Company faces various risks and uncertainties in its business operations. 
    We may experience significant challenges that could adversely affect our financial 
    condition and results of operations. The following are some of the key risks that 
    we have identified. See Note 15 for additional information.
    
    Our revenue growth may not be sustainable, and we may experience significant 
    volatility in our quarterly results. There can be no assurance that the Company 
    will be able to maintain its competitive position in the market.
    """
    
    preprocessor = TextPreprocessor()
    cleaned = preprocessor.clean_text(sample_text)
    stats = preprocessor.estimate_token_reduction(sample_text)
    
    print("=" * 80)
    print("TEXT PREPROCESSING TEST")
    print("=" * 80)
    print("\nORIGINAL TEXT:")
    print(sample_text)
    print("\nCLEANED TEXT:")
    print(cleaned)
    print("\nSTATISTICS:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print("=" * 80)


if __name__ == "__main__":
    test_preprocessor()
