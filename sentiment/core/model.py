# -*- coding: utf-8 -*-
"""
Model loading and initialization for sentiment analysis
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from . import config


def check_gpu():
    """Check GPU availability and print device information"""
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")


def load_model_and_tokenizer():
    """
    Load the sentiment analysis model and tokenizer optimized for A100
    
    Returns:
        tuple: (model, tokenizer, token_ids)
            - model: The loaded model
            - tokenizer: The loaded tokenizer
            - token_ids: Dictionary with token IDs for 'p', 'n', 'z'
    """
    print(f"Loading model: {config.MODEL_NAME}")
    print(f"GPU: A100 optimization mode")
    
    # Check for HF token
    if config.HF_TOKEN:
        print("Using Hugging Face token for authentication")
    else:
        print("WARNING: No HF_TOKEN found. You may need to set it if the model requires authentication.")
        print("   Get your token from: https://huggingface.co/settings/tokens")
    
    print("This may take a few minutes...")
    
    # Determine quantization config based on USE_4BIT setting
    quantization_config = None
    torch_dtype = torch.bfloat16  # A100 supports bfloat16 for better performance
    
    if config.USE_4BIT:
        print("Loading with 4-bit quantization...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        print("Loading with full precision (bfloat16) for maximum A100 speed")
    
    # Set max memory per device (leave room for activations)
    max_memory = {
        0: config.GPU_MAX_MEMORY,  # GPU 0 - A100 has lots of memory
        "cpu": config.CPU_MAX_MEMORY  # Allow CPU offload
    }
    
    # Choose attention implementation
    attn_impl = "flash_attention_2" if config.USE_FLASH_ATTENTION else "sdpa"
    print(f"Using attention implementation: {attn_impl}")
    
    # Load model with optimizations
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
        max_memory=max_memory,
        offload_folder=config.OFFLOAD_FOLDER,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
        token=config.HF_TOKEN
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME, 
        trust_remote_code=True,
        token=config.HF_TOKEN
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    model.eval()
    
    # Apply torch.compile if enabled (PyTorch 2.0+)
    if config.TORCH_COMPILE:
        try:
            print("Applying torch.compile for faster inference...")
            model = torch.compile(model, mode="reduce-overhead")
            print("torch.compile applied successfully")
        except Exception as e:
            print(f"WARNING: Could not apply torch.compile: {e}")
    
    print("Model loaded successfully!")
    print(f"Model device map: {model.hf_device_map}")
    
    # Get token IDs for p, n, z
    # Try with leading space (often works better for instruction-tuned models)
    try:
        token_ids = {
            'p': tokenizer.encode(' p', add_special_tokens=False)[-1],
            'n': tokenizer.encode(' n', add_special_tokens=False)[-1],
            'z': tokenizer.encode(' z', add_special_tokens=False)[-1]
        }
        print("Using token IDs with leading space")
    except:
        # Fallback to without space
        token_ids = {
            'p': tokenizer.encode('p', add_special_tokens=False)[0],
            'n': tokenizer.encode('n', add_special_tokens=False)[0],
            'z': tokenizer.encode('z', add_special_tokens=False)[0]
        }
        print("Using token IDs without leading space")
    
    print(f"\nToken IDs - p: {token_ids['p']}, n: {token_ids['n']}, z: {token_ids['z']}")
    
    return model, tokenizer, token_ids
