"""
Automated ML Model Training Script
This script automatically prepares data and trains the model
"""
import os
import sys
import subprocess
from pathlib import Path

def check_training_data():
    """Check if training data exists"""
    data_dir = Path('data')
    train_real = data_dir / 'train' / 'real'
    train_fake = data_dir / 'train' / 'fake'
    val_real = data_dir / 'val' / 'real'
    val_fake = data_dir / 'val' / 'fake'
    
    # Check for images
    train_real_count = 0
    train_fake_count = 0
    val_real_count = 0
    val_fake_count = 0
    
    if train_real.exists():
        train_real_count = len(list(train_real.glob('*.jpg'))) + len(list(train_real.glob('*.png')))
    if train_fake.exists():
        train_fake_count = len(list(train_fake.glob('*.jpg'))) + len(list(train_fake.glob('*.png')))
    if val_real.exists():
        val_real_count = len(list(val_real.glob('*.jpg'))) + len(list(val_real.glob('*.png')))
    if val_fake.exists():
        val_fake_count = len(list(val_fake.glob('*.jpg'))) + len(list(val_fake.glob('*.png')))
    
    return {
        'train_real': train_real_count,
        'train_fake': train_fake_count,
        'val_real': val_real_count,
        'val_fake': val_fake_count,
        'has_data': (train_real_count > 0 and train_fake_count > 0)
    }

def check_video_data():
    """Check if raw videos exist"""
    raw_videos_dir = Path('data/raw_videos')
    real_videos_dir = raw_videos_dir / 'real'
    fake_videos_dir = raw_videos_dir / 'fake'
    
    real_videos = []
    fake_videos = []
    
    if real_videos_dir.exists():
        real_videos = list(real_videos_dir.glob('*.mp4')) + \
                     list(real_videos_dir.glob('*.avi')) + \
                     list(real_videos_dir.glob('*.mov'))
    
    if fake_videos_dir.exists():
        fake_videos = list(fake_videos_dir.glob('*.mp4')) + \
                     list(fake_videos_dir.glob('*.avi')) + \
                     list(fake_videos_dir.glob('*.mov'))
    
    return {
        'real_count': len(real_videos),
        'fake_count': len(fake_videos),
        'has_videos': (len(real_videos) > 0 and len(fake_videos) > 0),
        'real_dir': str(real_videos_dir) if real_videos_dir.exists() else None,
        'fake_dir': str(fake_videos_dir) if fake_videos_dir.exists() else None
    }

def prepare_data_from_videos():
    """Automatically prepare training data from videos using improved extraction"""
    print("\n" + "="*60)
    print("STEP 1: PREPARING TRAINING DATA FROM VIDEOS")
    print("="*60)
    
    video_data = check_video_data()
    
    if not video_data['has_videos']:
        print("\n❌ No videos found in data/raw_videos/")
        print("\nPlease organize your videos:")
        print("  data/raw_videos/real/  - Put real videos here")
        print("  data/raw_videos/fake/  - Put fake videos here")
        return False
    
    print(f"\n✓ Found {video_data['real_count']} real videos")
    print(f"✓ Found {video_data['fake_count']} fake videos")
    print("\nExtracting and aligning faces from videos...")
    print("(Using improved face alignment method)")
    
    try:
        # Step 1: Extract faces with alignment
        temp_extracted = Path('data/temp_extracted')
        cmd1 = [
            sys.executable, 'src/extract_align_faces_mtcnn.py',
            '--input_dir', 'data/raw_videos',
            '--output_dir', str(temp_extracted),
            '--fps', '3',
            '--size', '224',
            '--device', 'cpu',  # or 'cuda' if available
            '--pick_largest'
        ]
        
        print("\nRunning face extraction...")
        result1 = subprocess.run(cmd1, check=True, capture_output=True, text=True)
        print(result1.stdout)
        
        # Step 2: Organize into train/val structure
        cmd2 = [
            sys.executable, 'src/organize_faces_for_training.py',
            '--extracted_dir', str(temp_extracted),
            '--output_dir', 'data',
            '--train_split', '0.8'
        ]
        
        print("\nOrganizing faces for training...")
        result2 = subprocess.run(cmd2, check=True, capture_output=True, text=True)
        print(result2.stdout)
        
        # Cleanup temp directory
        if temp_extracted.exists():
            import shutil
            shutil.rmtree(temp_extracted)
        
        return 

def train_model():
    """Automatically train the model"""
    print("\n" + "="*60)
    print("STEP 2: TRAINING THE MODEL")
    print("="*60)
    
    data_status = check_training_data()
    
    if not data_status['has_data']:
        print("\n❌ No training data found!")
        print("\nTraining data required:")
        print(f"  - Training real: {data_status['train_real']} images (need > 0)")
        print(f"  - Training fake: {data_status['train_fake']} images (need > 0)")
        return False
    
    print(f"\n✓ Training data found:")
    print(f"  - Training real: {data_status['train_real']} images")
    print(f"  - Training fake: {data_status['train_fake']} images")
    print(f"  - Validation real: {data_status['val_real']} images")
    print(f"  - Validation fake: {data_status['val_fake']} images")
    
    if data_status['train_real'] < 50 or data_status['train_fake'] < 50:
        print("\n⚠️  Warning: Low amount of training data (< 50 per class)")
        print("   Model may not train well. More data is recommended.")
    
    print("\nStarting training...")
    print("This may take a while depending on your data size and device...")
    
    try:
        # Determine device
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"\nUsing device: {device}")
        
        cmd = [
            sys.executable, 'src/train.py',
            '--data_dir', 'data',
            '--batch_size', '16',  # Smaller batch for stability
            '--num_epochs', '30',  # Reasonable number of epochs
            '--device', device,
            '--save_dir', 'models'
        ]
        
        print("\nTraining command:")
        print(" ".join(cmd))
        print("\n" + "-"*60)
        
        # Run training
        result = subprocess.run(cmd, check=True)
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nTrained models saved to: models/")
        print("  - models/best_model.pth (used by the app)")
        print("  - models/final_model.pth")
        print("  - models/training_history.json")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed: {e}")
        return False
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        return False
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        return False

def main():
    """Main automated training pipeline"""
    print("="*60)
    print("AUTOMATED ML MODEL TRAINING")
    print("="*60)
    
    # Check current status
    data_status = check_training_data()
    video_data = check_video_data()
    
    print("\nCurrent Status:")
    print(f"  Training data: {'✓ Ready' if data_status['has_data'] else '✗ Missing'}")
    print(f"  Raw videos: {'✓ Found' if video_data['has_videos'] else '✗ Missing'}")
    
    # Step 1: Prepare data if needed
    if not data_status['has_data']:
        if video_data['has_videos']:
            print("\n📥 Preparing data from videos...")
            if not prepare_data_from_videos():
                print("\n❌ Failed to prepare data. Please check your videos.")
                return
        else:
            print("\n❌ No training data or videos found!")
            print("\nPlease either:")
            print("  1. Put videos in data/raw_videos/real/ and data/raw_videos/fake/")
            print("  2. Or put face images directly in data/train/real/ and data/train/fake/")
            return
    else:
        print("\n✓ Training data already prepared, skipping data preparation...")
    
    # Step 2: Train model
    if train_model():
        print("\n" + "="*60)
        print("🎉 SUCCESS! Model is now trained and ready to use!")
        print("="*60)
        print("\nYou can now use the web app with the trained model:")
        print("  streamlit run web_app/app.py")
    else:
        print("\n" + "="*60)
        print("❌ TRAINING FAILED")
        print("="*60)
        print("\nPlease check the error messages above and try again.")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        sys.exit(1)
