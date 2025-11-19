"""
Training Data Preparation Script
Extracts faces from videos and organizes them into train/val folders for training
"""
import os
import cv2
import argparse
import shutil
from pathlib import Path
import random
from mtcnn import MTCNN
import sys

def extract_faces_from_video(video_path, output_dir, fps=3, min_face_size=50):
    """
    Extract faces from a video file
    
    Args:
        video_path: Path to input video
        output_dir: Directory to save extracted faces
        fps: Frames per second to extract
        min_face_size: Minimum face size to keep (pixels)
    
    Returns:
        Number of faces extracted
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Initialize face detector
    detector = MTCNN()
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30
    
    frame_interval = max(1, int(video_fps / fps))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_count = 0
    face_count = 0
    video_name = Path(video_path).stem
    
    print(f"Processing {video_path} ({total_frames} frames)...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            # Convert BGR to RGB for MTCNN
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = detector.detect_faces(frame_rgb)
            
            for i, face_data in enumerate(faces):
                try:
                    x, y, w, h = face_data['box']
                    confidence = face_data['confidence']
                    
                    # Filter by size and confidence
                    if w < min_face_size or h < min_face_size:
                        continue
                    if confidence < 0.9:  # High confidence threshold
                        continue
                    
                    # Extract face with padding
                    padding = 20
                    x1 = max(0, x - padding)
                    y1 = max(0, y - padding)
                    x2 = min(frame.shape[1], x + w + padding)
                    y2 = min(frame.shape[0], y + h + padding)
                    
                    face = frame[y1:y2, x1:x2]
                    
                    if face.size == 0:
                        continue
                    
                    # Resize to 224x224
                    face_resized = cv2.resize(face, (224, 224))
                    
                    # Save face
                    face_filename = f"{video_name}_frame{frame_count:05d}_face{i}.jpg"
                    face_path = os.path.join(output_dir, face_filename)
                    cv2.imwrite(face_path, face_resized)
                    face_count += 1
                    
                except Exception as e:
                    print(f"Error processing face: {e}")
                    continue
        
        frame_count += 1
        
        # Progress update
        if frame_count % 100 == 0:
            print(f"  Processed {frame_count}/{total_frames} frames, extracted {face_count} faces...")
    
    cap.release()
    print(f"✓ Extracted {face_count} faces from {video_path}")
    return face_count

def organize_training_data(
    real_videos_dir=None,
    fake_videos_dir=None,
    output_dir='data',
    train_split=0.8,
    fps=3,
    min_faces_per_video=5
):
    """
    Organize videos into training data structure
    
    Args:
        real_videos_dir: Directory containing real videos
        fake_videos_dir: Directory containing fake/deepfake videos
        output_dir: Root output directory
        train_split: Fraction of data for training (rest for validation)
        fps: Frames per second to extract
        min_faces_per_video: Minimum faces required per video
    """
    output_path = Path(output_dir)
    
    # Create directory structure
    train_real = output_path / 'train' / 'real'
    train_fake = output_path / 'train' / 'fake'
    val_real = output_path / 'val' / 'real'
    val_fake = output_path / 'val' / 'fake'
    
    for dir_path in [train_real, train_fake, val_real, val_fake]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Temporary directory for processing
    temp_dir = output_path / 'temp_faces'
    temp_dir.mkdir(exist_ok=True)
    
    total_real_faces = 0
    total_fake_faces = 0
    
    # Process real videos
    if real_videos_dir and os.path.exists(real_videos_dir):
        print(f"\n{'='*60}")
        print("Processing REAL videos...")
        print(f"{'='*60}")
        
        real_videos = list(Path(real_videos_dir).glob('*.mp4')) + \
                     list(Path(real_videos_dir).glob('*.avi')) + \
                     list(Path(real_videos_dir).glob('*.mov'))
        
        if not real_videos:
            print(f"Warning: No videos found in {real_videos_dir}")
        else:
            print(f"Found {len(real_videos)} real videos")
            
            for video_path in real_videos:
                try:
                    # Extract faces to temp directory
                    face_count = extract_faces_from_video(
                        str(video_path),
                        str(temp_dir),
                        fps=fps
                    )
                    
                    if face_count >= min_faces_per_video:
                        # Move faces to train or val
                        faces = list(temp_dir.glob('*.jpg'))
                        random.shuffle(faces)
                        
                        split_idx = int(len(faces) * train_split)
                        train_faces = faces[:split_idx]
                        val_faces = faces[split_idx:]
                        
                        # Move to appropriate directories
                        for face in train_faces:
                            shutil.move(str(face), str(train_real / face.name))
                        for face in val_faces:
                            shutil.move(str(face), str(val_real / face.name))
                        
                        total_real_faces += face_count
                        print(f"  Moved {len(train_faces)} to train, {len(val_faces)} to val")
                    else:
                        print(f"  Skipped (only {face_count} faces, need {min_faces_per_video})")
                        # Clean up
                        for face in temp_dir.glob('*.jpg'):
                            os.remove(face)
                
                except Exception as e:
                    print(f"  Error processing {video_path}: {e}")
                    continue
    
    # Process fake videos
    if fake_videos_dir and os.path.exists(fake_videos_dir):
        print(f"\n{'='*60}")
        print("Processing FAKE videos...")
        print(f"{'='*60}")
        
        fake_videos = list(Path(fake_videos_dir).glob('*.mp4')) + \
                     list(Path(fake_videos_dir).glob('*.avi')) + \
                     list(Path(fake_videos_dir).glob('*.mov'))
        
        if not fake_videos:
            print(f"Warning: No videos found in {fake_videos_dir}")
        else:
            print(f"Found {len(fake_videos)} fake videos")
            
            for video_path in fake_videos:
                try:
                    # Extract faces to temp directory
                    face_count = extract_faces_from_video(
                        str(video_path),
                        str(temp_dir),
                        fps=fps
                    )
                    
                    if face_count >= min_faces_per_video:
                        # Move faces to train or val
                        faces = list(temp_dir.glob('*.jpg'))
                        random.shuffle(faces)
                        
                        split_idx = int(len(faces) * train_split)
                        train_faces = faces[:split_idx]
                        val_faces = faces[split_idx:]
                        
                        # Move to appropriate directories
                        for face in train_faces:
                            shutil.move(str(face), str(train_fake / face.name))
                        for face in val_faces:
                            shutil.move(str(face), str(val_fake / face.name))
                        
                        total_fake_faces += face_count
                        print(f"  Moved {len(train_faces)} to train, {len(val_faces)} to val")
                    else:
                        print(f"  Skipped (only {face_count} faces, need {min_faces_per_video})")
                        # Clean up
                        for face in temp_dir.glob('*.jpg'):
                            os.remove(face)
                
                except Exception as e:
                    print(f"  Error processing {video_path}: {e}")
                    continue
    
    # Clean up temp directory
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    
    # Print summary
    print(f"\n{'='*60}")
    print("DATA PREPARATION SUMMARY")
    print(f"{'='*60}")
    
    train_real_count = len(list(train_real.glob('*.jpg')))
    train_fake_count = len(list(train_fake.glob('*.jpg')))
    val_real_count = len(list(val_real.glob('*.jpg')))
    val_fake_count = len(list(val_fake.glob('*.jpg')))
    
    print(f"\nTraining Set:")
    print(f"  Real faces: {train_real_count}")
    print(f"  Fake faces: {train_fake_count}")
    print(f"  Total: {train_real_count + train_fake_count}")
    
    print(f"\nValidation Set:")
    print(f"  Real faces: {val_real_count}")
    print(f"  Fake faces: {val_fake_count}")
    print(f"  Total: {val_real_count + val_fake_count}")
    
    print(f"\nOverall:")
    print(f"  Total real faces: {total_real_faces}")
    print(f"  Total fake faces: {total_fake_faces}")
    print(f"  Grand total: {total_real_faces + total_fake_faces}")
    
    # Check balance
    if train_real_count > 0 and train_fake_count > 0:
        ratio = min(train_real_count, train_fake_count) / max(train_real_count, train_fake_count)
        if ratio < 0.5:
            print(f"\n⚠️  Warning: Class imbalance detected (ratio: {ratio:.2f})")
            print("   Consider balancing your dataset for better training results.")
    
    print(f"\n✓ Data organized in: {output_dir}")
    print(f"  Ready for training!")

def main():
    parser = argparse.ArgumentParser(
        description='Prepare training data from videos',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  # Process videos from separate directories
  python src/prepare_training_data.py --real_videos data/real_videos --fake_videos data/fake_videos
  
  # Process with custom settings
  python src/prepare_training_data.py --real_videos data/real_videos --fake_videos data/fake_videos --fps 5 --train_split 0.8
        """
    )
    
    parser.add_argument('--real_videos', type=str, help='Directory containing real videos')
    parser.add_argument('--fake_videos', type=str, help='Directory containing fake/deepfake videos')
    parser.add_argument('--output_dir', type=str, default='data', help='Output directory for organized data')
    parser.add_argument('--train_split', type=float, default=0.8, help='Fraction for training (default: 0.8)')
    parser.add_argument('--fps', type=int, default=3, help='Frames per second to extract (default: 3)')
    parser.add_argument('--min_faces', type=int, default=5, help='Minimum faces per video (default: 5)')
    
    args = parser.parse_args()
    
    if not args.real_videos and not args.fake_videos:
        print("Error: At least one of --real_videos or --fake_videos must be specified")
        parser.print_help()
        sys.exit(1)
    
    try:
        organize_training_data(
            real_videos_dir=args.real_videos,
            fake_videos_dir=args.fake_videos,
            output_dir=args.output_dir,
            train_split=args.train_split,
            fps=args.fps,
            min_faces_per_video=args.min_faces
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()
