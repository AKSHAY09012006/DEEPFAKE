"""
Reset Model and Training Data
Deletes all trained models and optionally clears training data
"""
import os
import shutil
import argparse
from pathlib import Path

def reset_model(clear_data=False, clear_results=False):
    """Reset model and optionally clear data"""
    
    models_dir = Path('models')
    results_dir = Path('results')
    data_train_dir = Path('data/train')
    data_val_dir = Path('data/val')
    
    print("=" * 60)
    print("RESETTING MODEL AND DATA")
    print("=" * 60)
    
    # Delete models
    if models_dir.exists():
        print("\n🗑️  Deleting trained models...")
        for file in models_dir.glob('*.pth'):
            os.remove(file)
            print(f"   ✓ Deleted: {file.name}")
        for file in models_dir.glob('*.json'):
            os.remove(file)
            print(f"   ✓ Deleted: {file.name}")
        print("   ✓ Models directory cleared")
    else:
        print("\n✓ No models directory found")
    
    # Clear results
    if clear_results:
        if results_dir.exists():
            print("\n🗑️  Clearing results...")
            for file in results_dir.glob('*.json'):
                os.remove(file)
                print(f"   ✓ Deleted: {file.name}")
            print("   ✓ Results cleared")
    
    # Clear training data
    if clear_data:
        print("\n🗑️  Clearing training data...")
        if data_train_dir.exists():
            for subdir in ['real', 'fake']:
                train_subdir = data_train_dir / subdir
                if train_subdir.exists():
                    for file in train_subdir.glob('*.jpg'):
                        os.remove(file)
                    for file in train_subdir.glob('*.png'):
                        os.remove(file)
                    print(f"   ✓ Cleared: data/train/{subdir}/")
        
        if data_val_dir.exists():
            for subdir in ['real', 'fake']:
                val_subdir = data_val_dir / subdir
                if val_subdir.exists():
                    for file in val_subdir.glob('*.jpg'):
                        os.remove(file)
                    for file in val_subdir.glob('*.png'):
                        os.remove(file)
                    print(f"   ✓ Cleared: data/val/{subdir}/")
    
    print("\n" + "=" * 60)
    print("✅ RESET COMPLETE")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Prepare your training data:")
    print("   python src/prepare_training_data.py --real_videos data/raw_videos/real --fake_videos data/raw_videos/fake")
    print("2. Train the model:")
    print("   python src/train.py --data_dir data --num_epochs 50")
    print("=" * 60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Reset model and training data')
    parser.add_argument('--clear-data', action='store_true', help='Also clear training data')
    parser.add_argument('--clear-results', action='store_true', help='Also clear results')
    args = parser.parse_args()
    
    reset_model(clear_data=args.clear_data, clear_results=args.clear_results)
