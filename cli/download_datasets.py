"""
Dataset Download Utility
Downloads and prepares FER2013, RAVDESS, and GoEmotions datasets
"""
import os
import yaml
from pathlib import Path
import subprocess

def load_config():
    with open('config/datasets.yaml', 'r') as f:
        return yaml.safe_load(f)

def download_fer2013():
    """Download FER2013 dataset from Kaggle"""
    print("📥 Downloading FER2013 dataset...")
    print("⚠️  Note: You need to have Kaggle API credentials configured")
    print("   1. Go to https://www.kaggle.com/account")
    print("   2. Create API token and place kaggle.json in ~/.kaggle/")
    print("   3. Run: kaggle datasets download -d msambare/fer2013")
    print("\n   For manual download:")
    print("   Download from: https://www.kaggle.com/datasets/msambare/fer2013")
    print("   Extract to: datasets/raw/fer2013/")
    
def download_ravdess():
    """Download RAVDESS dataset using Hugging Face"""
    print("\n📥 Downloading RAVDESS dataset...")
    try:
        from datasets import load_dataset
        dataset = load_dataset("audiofolder", data_dir="ravdess", split="train")
        print("✓ RAVDESS dataset ready")
    except Exception as e:
        print(f"⚠️  Error: {e}")
        print("   Alternative: Download from https://zenodo.org/record/1188976")
        print("   Extract to: datasets/raw/ravdess/")

def download_goemotions():
    """Download GoEmotions dataset"""
    print("\n📥 Downloading GoEmotions dataset...")
    try:
        from datasets import load_dataset
        dataset = load_dataset("google-research-datasets/go_emotions", "simplified")
        dataset.save_to_disk("datasets/raw/goemotions")
        print("✓ GoEmotions dataset downloaded")
    except Exception as e:
        print(f"⚠️  Error: {e}")

def main():
    print("=" * 60)
    print("AI-Based Cross-Modality Mind State Decoder")
    print("Dataset Download Utility")
    print("=" * 60)
    
    config = load_config()
    
    # Create directories
    os.makedirs("datasets/raw/fer2013", exist_ok=True)
    os.makedirs("datasets/raw/ravdess", exist_ok=True)
    os.makedirs("datasets/raw/goemotions", exist_ok=True)
    os.makedirs("datasets/processed", exist_ok=True)
    
    download_fer2013()
    download_ravdess()
    download_goemotions()
    
    print("\n" + "=" * 60)
    print("✓ Dataset download instructions displayed")
    print("  Please follow the manual steps for datasets that require API keys")
    print("=" * 60)

if __name__ == "__main__":
    main()
