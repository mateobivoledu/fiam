# -*- coding: utf-8 -*-
"""
Alternative sentiment analysis implementation with better prompt formatting
"""
import torch
import numpy as np
import gc
import time
from . import config
from .text_preprocessor import TextPreprocessor


class SentimentAnalyzerV2:
    """
    Alternative sentiment analyzer with improved prompt formatting for instruction-tuned models
    """
    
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
        
        # Check if tokenizer has chat template
        self.has_chat_template = hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None
        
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
        
        if self.has_chat_template:
            print("Using model's chat template for prompts")
        else:
            print("WARNING: No chat template found, using custom prompt format")
    
    def chunk_text(self, text, max_tokens=None, overlap=None):
        """
        Split text into overlapping chunks based on token count.
        """
        if max_tokens is None:
            max_tokens = config.MAX_CHUNK_TOKENS
        if overlap is None:
            overlap = config.CHUNK_OVERLAP
        
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        chunks = []
        start = 0
        
        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
            
            if end >= len(tokens):
                break
            start = end - overlap
        
        return chunks
    
    def create_prompt(self, text_chunk):
        """
        Create a properly formatted prompt for sentiment analysis
        """
        if self.has_chat_template:
            # Use chat template
            messages = [
                {
                    "role": "user",
                    "content": (
                        f"Analyze the sentiment of this financial text excerpt and respond with ONLY one letter:\n"
                        f"'p' = positive sentiment (good news, optimistic outlook)\n"
                        f"'n' = negative sentiment (bad news, pessimistic outlook)\n"
                        f"'z' = neutral sentiment (factual, balanced)\n\n"
                        f"Text: {text_chunk}\n\n"
                        f"Your response (one letter only):"
                    )
                }
            ]
            
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except Exception as e:
                print(f"Warning: Failed to use chat template: {e}")
                # Fallback to simple format
                prompt = self._create_simple_prompt(text_chunk)
        else:
            prompt = self._create_simple_prompt(text_chunk)
        
        return prompt
    
    def _create_simple_prompt(self, text_chunk):
        """
        Create a simple prompt without chat template
        """
        return (
            "### Instruction:\n"
            "You are a financial analyst. Analyze the sentiment of the following text.\n"
            "Respond with ONLY one letter:\n"
            "- 'p' for positive sentiment (good news, growth, optimism)\n"
            "- 'n' for negative sentiment (bad news, decline, pessimism)\n"
            "- 'z' for neutral sentiment (factual, balanced, neither positive nor negative)\n\n"
            "### Financial Text:\n"
            f"{text_chunk}\n\n"
            "### Response (single letter):\n"
        )
    
    def get_sentiment_logprobs(self, text_chunk, max_retries=2):
        """
        Get sentiment probabilities for a single text chunk using improved prompting
        """
        for attempt in range(max_retries + 1):
            try:
                prompt = self.create_prompt(text_chunk)
                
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
        Get sentiment probabilities for multiple text chunks in a batch
        """
        if len(text_chunks) == 0:
            return []
        
        for attempt in range(max_retries + 1):
            try:
                prompts = [self.create_prompt(chunk) for chunk in text_chunks]
                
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
                    last_logits = out.logits[:, -1, :]
                
                results = []
                for i in range(last_logits.shape[0]):
                    logit_p = last_logits[i, self.token_ids['p']].item()
                    logit_n = last_logits[i, self.token_ids['n']].item()
                    logit_z = last_logits[i, self.token_ids['z']].item()
                    
                    logits_pnz = torch.tensor([logit_p, logit_n, logit_z])
                    probs_pnz = torch.softmax(logits_pnz, dim=0).tolist()
                    results.append((probs_pnz[0], probs_pnz[1], probs_pnz[2]))
                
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
        Process a full document by chunking and aggregating sentiment
        """
        if self.use_preprocessing and self.preprocessor:
            rf_text, mgmt_text = self.preprocessor.preprocess_filing(rf_text, mgmt_text)
        
        full_text = f"Risk Factors:\n{rf_text}\n\nManagement Discussion:\n{mgmt_text}"
        
        chunks = self.chunk_text(full_text)
        
        all_probs_p = []
        all_probs_n = []
        all_probs_z = []
        
        batch_size = config.BATCH_SIZE
        
        for batch_start in range(0, len(chunks), batch_size):
            batch_end = min(batch_start + batch_size, len(chunks))
            batch_chunks = chunks[batch_start:batch_end]
            
            try:
                batch_results = self.get_sentiment_logprobs_batch(batch_chunks)
                
                if batch_results is not None:
                    for prob_p, prob_n, prob_z in batch_results:
                        all_probs_p.append(prob_p)
                        all_probs_n.append(prob_n)
                        all_probs_z.append(prob_z)
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"  WARNING: Batch OOM, falling back to single-chunk processing")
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
                    
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    gc.collect()
                else:
                    print(f"  Warning: Error processing batch: {e}")
                continue
        
        if len(all_probs_p) == 0:
            return 0.0, 0.0, 0.0, 0
        
        avg_prob_p = np.mean(all_probs_p)
        avg_prob_n = np.mean(all_probs_n)
        avg_prob_z = np.mean(all_probs_z)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return avg_prob_p, avg_prob_n, avg_prob_z, len(chunks)


