"""
Organize extracted faces from extract_align_faces_mtcnn.py into train/val structure
"""
import os
import shutil
import random
from pathlib import Path
import argparse

def organize_faces(extracted_dir, output_dir, train_split=0.8):
    """
    Reorganize faces from video-based structure to train/val structure
    
    Input structure:
        extracted_dir/
            real/
                video1/
                    frame_000001.jpg
                    frame_000002.jpg
                video2/
                    frame_000001.jpg
            fake/
                video1/
                    frame_000001.jpg
    
    Output structure:
        output_dir/
            train/
                real/
                    face1.jpg
                    face2.jpg
                fake/
                    face1.jpg
            val/
                real/
                    face1.jpg
                fake/
                    face1.jpg
    """
    extracted_path = Path(extracted_dir)
    output_path = Path(output_dir)
    
    # Create output directories
    train_real = output_path / 'train' / 'real'
    train_fake = output_path / 'train' / 'fake'
    val_real = output_path / 'val' / 'real'
    val_fake = output_path / 'val' / 'fake'
    
    for d in [train_real, train_fake, val_real, val_fake]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Process each class
    for class_dir in ['real', 'fake']:
        class_path = extracted_path / class_dir
        if not class_path.exists():
            print(f"Warning: {class_path} not found, skipping...")
            continue
        
        # Collect all face images
        all_faces = []
        for video_dir in class_path.iterdir():
            if video_dir.is_dir():
                faces = list(video_dir.glob('*.jpg')) + list(video_dir.glob('*.png'))
                all_faces.extend(faces)
        
        if len(all_faces) == 0:
            print(f"Warning: No faces found in {class_path}")
            continue
        
        # Shuffle and split
        random.shuffle(all_faces)
        split_idx = int(len(all_faces) * train_split)
        train_faces = all_faces[:split_idx]
        val_faces = all_faces[split_idx:]
        
        # Copy to train
        train_dest = train_real if class_dir == 'real' else train_fake
        for i, face in enumerate(train_faces):
            shutil.copy(face, train_dest / f'{class_dir}_{i:06d}.jpg')
        
        # Copy to val
        val_dest = val_real if class_dir == 'real' else val_fake
        for i, face in enumerate(val_faces):
            shutil.copy(face, val_dest / f'{class_dir}_{i:06d}.jpg')
        
        print(f"{class_dir}: {len(train_faces)} train, {len(val_faces)} val")

def main():
    parser = argparse.ArgumentParser(description='Organize extracted faces for training')
    parser.add_argument('--extracted_dir', type=str, required=True, help='Directory with extracted faces (from extract_align_faces_mtcnn.py)')
    parser.add_argument('--output_dir', type=str, default='data', help='Output directory for train/val structure')
    parser.add_argument('--train_split', type=float, default=0.8, help='Fraction for training (default: 0.8)')
    args = parser.parse_args()
    
    organize_faces(args.extracted_dir, args.output_dir, args.train_split)
    print("Done! Faces organized for training.")

if __name__ == '__main__':
    main()
