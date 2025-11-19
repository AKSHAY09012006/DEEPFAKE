# Simple face detection using MTCNN
import os
import argparse
import glob
import cv2
import sys
from pathlib import Path
from mtcnn import MTCNN

def extract_frames(video_path, out_dir, fps=5):
    """Extract frames from video using OpenCV (no ffmpeg required)"""
    os.makedirs(out_dir, exist_ok=True)
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")
    
    # Get video properties
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30  # Default fallback
    
    # Calculate frame interval
    frame_interval = max(1, int(video_fps / fps))
    
    frame_count = 0
    saved_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Save frame at specified intervals
            if frame_count % frame_interval == 0:
                frame_filename = os.path.join(out_dir, f'frame_{saved_count:05d}.jpg')
                cv2.imwrite(frame_filename, frame)
                saved_count += 1
            
            frame_count += 1
        
        print(f"Extracted {saved_count} frames to {out_dir}")
        
    except Exception as e:
        raise RuntimeError(f"Error extracting frames: {e}")
    finally:
        cap.release()
    
    if saved_count == 0:
        raise RuntimeError("No frames were extracted from the video")

def detect_faces(frames_dir, out_dir):
    """Detect faces in frames using MTCNN"""
    try:
        detector = MTCNN()
    except Exception as e:
        raise RuntimeError(f"Failed to initialize MTCNN: {e}")
    
    os.makedirs(out_dir, exist_ok=True)
    frames = sorted(glob.glob(os.path.join(frames_dir, '*.jpg')))
    
    if not frames:
        raise RuntimeError(f"No frames found in {frames_dir}")
    
    print(f"Found {len(frames)} frames")
    faces_detected = 0
    
    for f in frames:
        try:
            img = cv2.imread(f)
            if img is None:
                print(f"Warning: Could not read {f}")
                continue
            
            # Convert BGR to RGB for MTCNN
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = detector.detect_faces(img_rgb)
            base = os.path.splitext(os.path.basename(f))[0]
            
            for i, r in enumerate(res):
                try:
                    x, y, w, h = r['box']
                    x, y = max(0, x), max(0, y)
                    face = img[y:y+h, x:x+w]
                    
                    if face.size == 0:
                        continue
                    
                    face = cv2.resize(face, (224, 224))
                    outp = os.path.join(out_dir, f'{base}_face{i}.jpg')
                    cv2.imwrite(outp, face)
                    faces_detected += 1
                except Exception as e:
                    print(f"Error processing face {i} in {f}: {e}")
                    continue
        
        except Exception as e:
            print(f"Error processing frame {f}: {e}")
            continue
    
    print(f"Face detection complete. {faces_detected} faces saved to {out_dir}")
    
    if faces_detected == 0:
        raise RuntimeError("No faces were detected in any frames")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract frames and detect faces from video')
    parser.add_argument('--video', type=str, help='Input video path', required=True)
    parser.add_argument('--frames_dir', type=str, default='data/frames', help='Output frames dir')
    parser.add_argument('--faces_dir', type=str, default='data/faces', help='Output faces dir')
    parser.add_argument('--fps', type=int, default=5, help='Frames per second to extract')
    args = parser.parse_args()
    
    try:
        extract_frames(args.video, args.frames_dir, fps=args.fps)
        detect_faces(args.frames_dir, args.faces_dir)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
