"""
Simple script to add a single video to the training dataset
Usage: python src/add_video_to_dataset.py --video path/to/video.mp4 --label real
"""
import os
import cv2
import argparse
import shutil
from pathlib import Path
import random
from mtcnn import MTCNN
import sys

def extract_faces_from_video(video_path, output_dir, fps=3):
    """Extract faces from video"""
    os.makedirs(output_dir, exist_ok=True)
    detector = MTCNN()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30
    
    frame_interval = max(1, int(video_fps / fps))
    frame_count = 0
    face_count = 0
    video_name = Path(video_path).stem
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = detector.detect_faces(frame_rgb)
            
            for i, face_data in enumerate(faces):
                try:
                    x, y, w, h = face_data['box']
                    if w < 50 or h < 50 or face_data['confidence'] < 0.9:
                        continue
                    
                    padding = 20
                    x1, y1 = max(0, x - padding), max(0, y - padding)
                    x2, y2 = min(frame.shape[1], x + w + padding), min(frame.shape[0], y + h + padding)
                    
                    face = frame[y1:y2, x1:x2]
                    if face.size == 0:
                        continue
                    
                    face_resized = cv2.resize(face, (224, 224))
                    face_filename = f"{video_name}_frame{frame_count:05d}_face{i}.jpg"
                    cv2.imwrite(os.path.join(output_dir, face_filename), face_resized)
                    face_count += 1
                except:
                    continue
        
        frame_count += 1
    
    cap.release()
    return face_count

def main():
    parser = argparse.ArgumentParser(description='Add a video to training dataset')
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--label', type=str, required=True, choices=['real', 'fake'], help='Label: real or fake')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--split', type=str, default='auto', choices=['train', 'val', 'auto'], 
                       help='Which split to add to (auto = random)')
    parser.add_argument('--fps', type=int, default=3, help='Frames per second to extract')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
    
    # Determine split
    if args.split == 'auto':
        args.split = 'train' if random.random() < 0.8 else 'val'
    
    # Create output directory
    output_dir = Path(args.data_dir) / args.split / args.label
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract faces
    print(f"Extracting faces from {args.video}...")
    face_count = extract_faces_from_video(args.video, str(output_dir), fps=args.fps)
    
    print(f"✓ Extracted {face_count} faces")
    print(f"✓ Saved to: {output_dir}")
    print(f"✓ Label: {args.label}, Split: {args.split}")

if __name__ == '__main__':
    main()
```

