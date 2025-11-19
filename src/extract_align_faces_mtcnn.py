"""
extract_align_faces_mtcnn.py

Usage:
    python extract_align_faces_mtcnn.py --input_dir /path/to/videos --output_dir /path/to/output \
        --fps 2 --size 224 --device cuda

What it expects:
- Input directory should contain two subfolders: `real/` and `fake/` (or any class names).
  Each class folder should contain video files (.mp4, .mov, .avi, ...).

- The script will create the same class subfolders under output_dir and, for each video,
  a subfolder with the video filename (without extension) containing aligned face images.

Requirements:
    pip install facenet-pytorch opencv-python tqdm numpy torch

What it does:
- Reads each video at a sampling rate specified by --fps (frames-per-second sampled).
- Runs MTCNN face detection on each sampled frame.
- Picks the largest detected face (configurable) and aligns the face using eye landmarks
  so faces are horizontally leveled.
- Saves cropped, aligned, resized face images as JPEGs under:
    output_dir/<class>/<video_id>/frame_000001.jpg

Notes:
- The script focuses on a practical, robust pipeline for creating the `real/` and `fake/`
  face-folder structure used for training. Adjust parameters (min_face_size, detection thresholds)
  for your dataset.
"""

import argparse
import os
from pathlib import Path
import cv2
import numpy as np
from facenet_pytorch import MTCNN
from tqdm import tqdm
import torch

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def align_face(img, landmarks, output_size=224, eye_destination=(0.35, 0.35)):
    """
    Align face so that the eyes are horizontal and positioned at `eye_destination` fraction
    of the output image (x_frac, y_frac).
    landmarks: 5 points returned by facenet-pytorch: [left_eye, right_eye, nose, mouth_left, mouth_right]
    img: HxWxC RGB image (numpy)
    Returns: aligned RGB image of shape (output_size, output_size, 3)
    """
    # landmarks are (x, y) for the five points
    left_eye = landmarks[0]
    right_eye = landmarks[1]
    
    # compute center between eyes
    eye_center = ((left_eye[0] + right_eye[0]) / 2.0, (left_eye[1] + right_eye[1]) / 2.0)
    
    # angle between the eyes
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dy, dx))
    
    # desired distance between eyes after scaling (as fraction of output)
    desired_eye_dist = (1.0 - 2.0 * eye_destination[0]) * output_size
    
    # current distance
    current_eye_dist = np.sqrt(dx * dx + dy * dy)
    if current_eye_dist < 1e-6:
        scale = 1.0
    else:
        scale = desired_eye_dist / current_eye_dist
    
    # compute affine transform
    # center, scale and rotate around eye_center
    M = cv2.getRotationMatrix2D(eye_center, angle, scale)
    
    # update translation so that eye_center maps to destination
    tx = output_size * eye_destination[0]
    ty = output_size * eye_destination[1]
    M[0, 2] += (tx - eye_center[0])
    M[1, 2] += (ty - eye_center[1])
    
    aligned = cv2.warpAffine(img, M, (output_size, output_size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return aligned

def process_video(video_path: Path, out_dir: Path, mtcnn: MTCNN, fps_sample: float = 2.0, size: int = 224, pick_largest=True, min_face_size=20):
    """
    Extract frames from video, detect faces with mtcnn, align and save crops.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] could not open video: {video_path}")
        return 0
    
    vid_name = video_path.stem
    dest_folder = out_dir / vid_name
    ensure_dir(dest_folder)
    
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0 or np.isnan(video_fps):
        video_fps = 25.0
    
    frame_interval = max(1, int(round(video_fps / fps_sample)))
    total_saved = 0
    frame_idx = 0
    save_idx = 0
    
    # We'll collect frames in a small batch to reduce overhead of mtcnn calls (if GPU can handle it)
    batch_frames = []
    batch_frame_indices = []
    BATCH_SIZE = 8
    
    pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // frame_interval) + 1, desc=video_path.name)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % frame_interval == 0:
            # convert BGR -> RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            batch_frames.append(rgb)
            batch_frame_indices.append(frame_idx)
            
            if len(batch_frames) >= BATCH_SIZE:
                # run mtcnn on batch
                boxes, probs, landmarks = mtcnn.detect(batch_frames, landmarks=True)
                
                for i, (bxs, p, lmk) in enumerate(zip(boxes, probs, landmarks)):
                    fi = batch_frame_indices[i]
                    if bxs is None or len(bxs) == 0:
                        # no faces
                        continue
                    
                    # optionally filter by min size
                    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in bxs]
                    if pick_largest:
                        idx = int(np.argmax(areas))
                        face_landmarks = lmk[idx]
                        # align and crop
                        aligned = align_face(batch_frames[i], face_landmarks, output_size=size)
                        out_path = dest_folder / f'frame_{save_idx:06d}.jpg'
                        # convert RGB->BGR for cv2.imwrite
                        cv2.imwrite(str(out_path), cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        save_idx += 1
                        total_saved += 1
                    else:
                        # save all detected faces
                        for j in range(len(bxs)):
                            face_landmarks = lmk[j]
                            aligned = align_face(batch_frames[i], face_landmarks, output_size=size)
                            out_path = dest_folder / f'frame_{save_idx:06d}.jpg'
                            cv2.imwrite(str(out_path), cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                            save_idx += 1
                            total_saved += 1
                
                batch_frames = []
                batch_frame_indices = []
                pbar.update(BATCH_SIZE)
        
        frame_idx += 1
    
    # flush remaining frames
    if len(batch_frames) > 0:
        boxes, probs, landmarks = mtcnn.detect(batch_frames, landmarks=True)
        for i, (bxs, p, lmk) in enumerate(zip(boxes, probs, landmarks)):
            if bxs is None or len(bxs) == 0:
                continue
            if pick_largest:
                areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in bxs]
                idx = int(np.argmax(areas))
                face_landmarks = lmk[idx]
                aligned = align_face(batch_frames[i], face_landmarks, output_size=size)
                out_path = dest_folder / f'frame_{save_idx:06d}.jpg'
                cv2.imwrite(str(out_path), cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                save_idx += 1
                total_saved += 1
            else:
                for j in range(len(bxs)):
                    face_landmarks = lmk[j]
                    aligned = align_face(batch_frames[i], face_landmarks, output_size=size)
                    out_path = dest_folder / f'frame_{save_idx:06d}.jpg'
                    cv2.imwrite(str(out_path), cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    save_idx += 1
                    total_saved += 1
        pbar.update(len(batch_frames))
    
    pbar.close()
    cap.release()
    return total_saved

def iter_videos_in_class(class_dir: Path, exts=('.mp4', '.avi', '.mov', '.mkv', '.webm')):
    for p in sorted(class_dir.glob('*')):
        if p.suffix.lower() in exts and p.is_file():
            yield p

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True, help='Path with class subfolders (e.g., real/, fake/) containing videos')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to save extracted aligned faces')
    parser.add_argument('--fps', type=float, default=2.0, help='Frames per second to sample (per video)')
    parser.add_argument('--size', type=int, default=224, help='Output face size (square)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='cpu or cuda')
    parser.add_argument('--min_face_size', type=int, default=20, help='Minimum face size in pixels (filtering)')
    parser.add_argument('--pick_largest', action='store_true', help='Save only the largest face per frame')
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    
    # initialize MTCNN
    mtcnn = MTCNN(keep_all=True, device=args.device)
    
    classes = [d for d in sorted(input_dir.iterdir()) if d.is_dir()]
    if len(classes) == 0:
        raise RuntimeError(f'No class subfolders found in {input_dir}. Expected folders like real/ fake/')
    
    total = 0
    for cls in classes:
        class_out = output_dir / cls.name
        ensure_dir(class_out)
        print(f"Processing class '{cls.name}'")
        for vid in iter_videos_in_class(cls):
            print(f"  -> {vid.name}")
            saved = process_video(vid, class_out, mtcnn, fps_sample=args.fps, size=args.size, pick_largest=args.pick_largest, min_face_size=args.min_face_size)
            print(f"     saved {saved} aligned faces")
            total += saved
    
    print(f"Done. Total saved faces: {total}")

if __name__ == '__main__':
    main()
