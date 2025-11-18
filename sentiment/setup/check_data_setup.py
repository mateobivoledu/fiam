#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script to verify data folder setup and check available files
"""
import os
import glob
import zipfile
from core import config


def check_data_setup():
    """Check if data folder is properly configured and accessible"""
    print("=" * 80)
    print("SEC Data Setup Verification")
    print("=" * 80)
    
    # Check configured path
    print(f"\n Configured path:")
    print(f"   {config.ROOT_SEC_DATA_FOLDER_PATH}")
    
    # Check if path exists
    if not os.path.exists(config.ROOT_SEC_DATA_FOLDER_PATH):
        print("\n ERROR: Path does not exist!")
        print("\n Solutions:")
        print("   1. Create the folder:")
        print(f"      mkdir \"{config.ROOT_SEC_DATA_FOLDER_PATH}\"")
        print("   2. Update the path in config.py to match your actual data location")
        print("   3. If using Google Drive Desktop, check the drive letter (usually G:)")
        return False
    
    print("\n Path exists!")
    
    # List all files in the folder
    all_files = os.listdir(config.ROOT_SEC_DATA_FOLDER_PATH)
    
    if not all_files:
        print("\nWARNING:  WARNING: Folder is empty!")
        print("\n Next steps:")
        print("   1. Download your SEC filing zip files to this folder")
        print("   2. Files should be named: 2005.zip, 2006.zip, etc.")
        print("   3. Each zip should contain: text_us_YEAR.pkl")
        return False
    
    print(f"\n Found {len(all_files)} files/folders:")
    
    # Check for zip files
    zip_files = [f for f in all_files if f.endswith('.zip')]
    
    if not zip_files:
        print("\nWARNING:  No .zip files found")
        print("\nFiles in folder:")
        for f in all_files[:20]:  # Show first 20
            print(f"   • {f}")
        return False
    
    print("\n ZIP files found:")
    years = []
    for zip_file in sorted(zip_files):
        zip_path = os.path.join(config.ROOT_SEC_DATA_FOLDER_PATH, zip_file)
        file_size = os.path.getsize(zip_path) / (1024**2)  # MB
        
        # Try to extract year from filename
        year = zip_file.replace('.zip', '')
        years.append(year)
        
        print(f"   • {zip_file:20s} ({file_size:>8.2f} MB)")
        
        # Check contents of zip
        try:
            with zipfile.ZipFile(zip_path, 'r') as zf:
                contents = zf.namelist()
                expected_pickle = f"text_us_{year}.pkl"
                if expected_pickle in contents:
                    print(f"       Contains {expected_pickle}")
                else:
                    print(f"       Expected {expected_pickle} not found")
                    print(f"      Contents: {', '.join(contents[:5])}")
        except Exception as e:
            print(f"       Error reading zip: {e}")
    
    print(f"\n Summary:")
    print(f"   Available years: {', '.join(sorted(years))}")
    print(f"   Total data files: {len(zip_files)}")
    
    print("\n Data setup looks good!")
    print("\n Next steps:")
    print("   1. Run: python test_speed.py")
    print("   2. Or run: python main.py")
    
    return True


if __name__ == "__main__":
    check_data_setup()
