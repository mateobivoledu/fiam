#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick start script for Lightning.ai
Run this first to set up everything automatically
"""
import os
import subprocess
import sys


def run_command(cmd, description):
    """Run a shell command and print status"""
    print(f"\n{'='*80}")
    print(f" {description}")
    print(f"{'='*80}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.returncode != 0:
        print(f"WARNING:  Warning: {result.stderr}")
    return result.returncode == 0


def install_dependencies():
    """Install all required packages"""
    print("\n Installing dependencies...")
    run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing Python packages"
    )


def setup_data_folder():
    """Create data folder if it doesn't exist"""
    print("\n Setting up data folder...")
    os.makedirs("./data", exist_ok=True)
    print(" Data folder created: ./data")


def check_gpu():
    """Check if GPU is available"""
    print("\n Checking GPU availability...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f" GPU available: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print("WARNING:  No GPU detected. This will be VERY slow on CPU.")
            return False
    except ImportError:
        print(" PyTorch not installed yet")
        return False


def main():
    """Main quick start script"""
    print("=" * 80)
    print(" Lightning.ai Quick Start Setup")
    print("=" * 80)
    
    # Step 1: Install dependencies
    install_dependencies()
    
    # Step 2: Check GPU
    check_gpu()
    
    # Step 3: Create data folder
    setup_data_folder()
    
    # Step 4: Instructions
    print("\n" + "=" * 80)
    print(" Basic setup complete!")
    print("=" * 80)
    
    print("\n NEXT STEPS:\n")
    print("1⃣  Download your data from Google Drive:")
    print("   python download_from_gdrive.py")
    print("   (Just press Enter to use the pre-configured folder)")
    print()
    print("   Or fully automated:")
    print("   python download_from_gdrive.py --auto")
    print()
    print("2⃣  Verify data is set up correctly:")
    print("   python check_data_setup.py")
    print()
    print("3⃣  Run speed test (recommended):")
    print("   python test_speed.py")
    print()
    print("4⃣  Process full dataset:")
    print("   python main.py")
    print()
    print(" TIP: See LIGHTNING_AI_SETUP.md for detailed instructions")
    print("=" * 80)


if __name__ == "__main__":
    main()
