# -*- coding: utf-8 -*-
"""
Core sentiment analysis functionality
"""
import torch
import numpy as np
import gc
import time
from . import config
from .text_preprocessor import TextPreprocessor


class SentimentAnalyzer:
    """Sentiment analyzer for financial text using a causal language model"""
    
    def __init__(self, model, tokenizer, token_ids, use_preprocessing=True):
        """
        Initialize the sentiment analyzer
        
        Args:
            model: The loaded causal language model
            tokenizer: The tokenizer for the model
            token_ids: Dictionary with token IDs for 'p', 'n', 'z'
            use_preprocessing: Whether to use text preprocessing to remove filler words
        """
        self.model = model
        self.tokenizer = tokenizer
        self.token_ids = token_ids
        self.use_preprocessing = use_preprocessing
        
        if use_preprocessing:
            self.preprocessor = TextPreprocessor(
                remove_filler_words=True,
                remove_boilerplate=True,
                min_word_length=2
            )
            print("Text preprocessing enabled (filler word removal)")
        else:
            self.preprocessor = None
            print("WARNING: Text preprocessing disabled")
    
    def chunk_text(self, text, max_tokens=None, overlap=None):
        """
        Split text into overlapping chunks based on token count.
        
        Args:
            text: The text to chunk
            max_tokens: Maximum tokens per chunk (default from config)
            overlap: Token overlap between chunks (default from config)
        
        Returns:
            list: List of text chunks
        """
        if max_tokens is None:
            max_tokens = config.MAX_CHUNK_TOKENS
        if overlap is None:
            overlap = config.CHUNK_OVERLAP
        
        # Tokenize the full text
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        chunks = []
        start = 0
        
        while start < len(tokens):
            # Get chunk
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            
            # Decode back to text
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
            
            # Move start position with overlap
            if end >= len(tokens):
                break
            start = end - overlap
        
        return chunks
    
    def get_sentiment_logprobs(self, text_chunk, max_retries=2):
        """
        Get sentiment probabilities for a single text chunk
        
        Args:
            text_chunk: The text chunk to analyze
            max_retries: Number of retries on OOM errors
        
        Returns:
            tuple: (prob_p, prob_n, prob_z) - probabilities for positive, negative, neutral
        """
        for attempt in range(max_retries + 1):
            try:
                prompt = (
                    "Analyze the sentiment of the following financial filing excerpt.\n"
                    "Respond with ONLY ONE letter:\n"
                    "- 'p' for positive sentiment\n"
                    "- 'n' for negative sentiment\n"
                    "- 'z' for neutral sentiment\n\n"
                    "Filing text:\n" + text_chunk + "\n\nSentiment:"
                )
                inputs = self.tokenizer(
                    prompt, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=config.MAX_CHUNK_TOKENS,
                    padding=True
                )
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    out = self.model(**inputs, use_cache=False)
                    # logits shape: [batch, seq_len, vocab]
                    last_logits = out.logits[:, -1, :].squeeze(0)
                
                logit_p = last_logits[self.token_ids['p']].item()
                logit_n = last_logits[self.token_ids['n']].item()
                logit_z = last_logits[self.token_ids['z']].item()
                
                logits_pnz = torch.tensor(
                    [logit_p, logit_n, logit_z], 
                    device=last_logits.device
                )
                probs_pnz = torch.softmax(logits_pnz, dim=0).tolist()
                
                # Cleanup
                del out, last_logits, logits_pnz
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                return probs_pnz[0], probs_pnz[1], probs_pnz[2]
            
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and attempt < max_retries:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    gc.collect()
                    time.sleep(0.5)
                    continue
                raise
    
    def get_sentiment_logprobs_batch(self, text_chunks, max_retries=2):
        """
        Get sentiment probabilities for multiple text chunks in a batch (OPTIMIZED for A100)
        
        Args:
            text_chunks: List of text chunks to analyze
            max_retries: Number of retries on OOM errors
        
        Returns:
            list of tuples: [(prob_p, prob_n, prob_z), ...] for each chunk
        """
        if len(text_chunks) == 0:
            return []
        
        for attempt in range(max_retries + 1):
            try:
                # Create prompts for all chunks
                prompts = [
                    (
                        "Analyze the sentiment of the following financial filing excerpt.\n"
                        "Respond with ONLY ONE letter:\n"
                        "- 'p' for positive sentiment\n"
                        "- 'n' for negative sentiment\n"
                        "- 'z' for neutral sentiment\n\n"
                        "Filing text:\n" + chunk + "\n\nSentiment:"
                    )
                    for chunk in text_chunks
                ]
                
                # Batch tokenization
                inputs = self.tokenizer(
                    prompts, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=config.MAX_CHUNK_TOKENS,
                    padding=True
                )
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    out = self.model(**inputs, use_cache=False)
                    # logits shape: [batch_size, seq_len, vocab]
                    last_logits = out.logits[:, -1, :]  # [batch_size, vocab]
                
                # Extract probabilities for each item in batch
                results = []
                for i in range(last_logits.shape[0]):
                    logit_p = last_logits[i, self.token_ids['p']].item()
                    logit_n = last_logits[i, self.token_ids['n']].item()
                    logit_z = last_logits[i, self.token_ids['z']].item()
                    
                    logits_pnz = torch.tensor([logit_p, logit_n, logit_z])
                    probs_pnz = torch.softmax(logits_pnz, dim=0).tolist()
                    results.append((probs_pnz[0], probs_pnz[1], probs_pnz[2]))
                
                # Cleanup
                del out, last_logits
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                return results
            
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and attempt < max_retries:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    gc.collect()
                    time.sleep(0.5)
                    continue
                raise
    
    def process_document(self, rf_text, mgmt_text):
        """
        Process a full document by chunking and aggregating sentiment.
        OPTIMIZED: Uses batch processing for A100.
        
        Args:
            rf_text: Risk Factors section text
            mgmt_text: Management Discussion section text
        
        Returns:
            tuple: (avg_prob_p, avg_prob_n, avg_prob_z, num_chunks)
        """
        # Preprocess text if enabled
        if self.use_preprocessing and self.preprocessor:
            rf_text, mgmt_text = self.preprocessor.preprocess_filing(rf_text, mgmt_text)
        
        # Combine rf and mgmt sections
        full_text = f"Risk Factors:\n{rf_text}\n\nManagement Discussion:\n{mgmt_text}"
        
        # Chunk the document
        chunks = self.chunk_text(full_text)
        
        # Process chunks in batches for better GPU utilization
        all_probs_p = []
        all_probs_n = []
        all_probs_z = []
        
        batch_size = config.BATCH_SIZE
        
        for batch_start in range(0, len(chunks), batch_size):
            batch_end = min(batch_start + batch_size, len(chunks))
            batch_chunks = chunks[batch_start:batch_end]
            
            try:
                # Process batch
                batch_results = self.get_sentiment_logprobs_batch(batch_chunks)
                
                # Aggregate results (type check: ensure batch_results is not None)
                if batch_results is not None:
                    for prob_p, prob_n, prob_z in batch_results:
                        all_probs_p.append(prob_p)
                        all_probs_n.append(prob_n)
                        all_probs_z.append(prob_z)
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"  WARNING: Batch OOM, falling back to single-chunk processing for batch {batch_start}-{batch_end}")
                    # Fallback to single chunk processing for this batch
                    for chunk in batch_chunks:
                        try:
                            result = self.get_sentiment_logprobs(chunk)
                            if result is not None:
                                prob_p, prob_n, prob_z = result
                                all_probs_p.append(prob_p)
                                all_probs_n.append(prob_n)
                                all_probs_z.append(prob_z)
                        except Exception as inner_e:
                            print(f"  WARNING: Skipping chunk due to error: {inner_e}")
                            continue
                    
                    # Cleanup after OOM
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    gc.collect()
                else:
                    print(f"  Warning: Error processing batch {batch_start}-{batch_end}: {e}")
                continue
        
        # Aggregate probabilities (average across chunks)
        if len(all_probs_p) == 0:
            return 0.0, 0.0, 0.0, 0  # Failed to process any chunks
        
        avg_prob_p = np.mean(all_probs_p)
        avg_prob_n = np.mean(all_probs_n)
        avg_prob_z = np.mean(all_probs_z)
        
        # Final cleanup (less aggressive since we're batching)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return avg_prob_p, avg_prob_n, avg_prob_z, len(chunks)
