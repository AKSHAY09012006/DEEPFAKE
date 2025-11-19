# Deepfake detection inference using trained model
import os
import glob
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import json
from pathlib import Path
import sys

def load_model(model_path='models/best_model.pth', device='cpu'):
    """Load trained model"""
    try:
        from torchvision.models import efficientnet_b0
        try:
            backbone = efficientnet_b0(pretrained=False)
            num_features = backbone.classifier[1].in_features
            backbone.classifier = torch.nn.Sequential(
                torch.nn.Dropout(0.3),
                torch.nn.Linear(num_features, 128),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(128, 1)
            )
        except:
            from torchvision import models
            backbone = models.resnet50(pretrained=False)
            num_features = backbone.fc.in_features
            backbone.fc = torch.nn.Sequential(
                torch.nn.Dropout(0.3),
                torch.nn.Linear(num_features, 128),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(128, 1)
            )
        
        model = backbone
        model = model.to(device)
        
        # Load trained weights if available
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded trained model from {model_path}")
            else:
                model.load_state_dict(checkpoint)
                print(f"Loaded model weights from {model_path}")
        else:
            print(f"Warning: Model file not found at {model_path}")
            print("Using untrained model (random weights)")
        
        model.eval()
        return model
        
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")

def infer_faces(faces_dir, out_json='results/report.json', device='cpu', model_path='models/best_model.pth'):
    """Run inference on detected faces"""
    # Ensure output directory exists
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not os.path.exists(faces_dir):
        raise FileNotFoundError(f"Faces directory not found: {faces_dir}")
    
    try:
        model = load_model(model_path=model_path, device=device)
    except Exception as e:
        raise RuntimeError(f"Model loading failed: {e}")
    
    tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    faces = sorted(glob.glob(os.path.join(faces_dir, '*.jpg')))
    
    if not faces:
        print(f"Warning: No face images found in {faces_dir}")
        results = {'faces': [], 'aggregate_score': 0.0}
        with open(out_json, 'w') as fh:
            json.dump(results, fh, indent=2)
        return results
    
    results = {'faces': [], 'aggregate_score': None}
    scores = []
    
    print(f"Processing {len(faces)} face images...")
    
    for f in faces:
        try:
            img = Image.open(f).convert('RGB')
            x = tf(img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                out = model(x)
                score = float(torch.sigmoid(out).item())
            
            scores.append(score)
            results['faces'].append({
                'path': os.path.basename(f),
                'score': score
            })
        except Exception as e:
            print(f"Error processing {f}: {e}")
            continue
    
    if not scores:
        raise RuntimeError("No faces were successfully processed")
    
    agg = float(np.mean(scores))
    results['aggregate_score'] = agg
    
    try:
        with open(out_json, 'w') as fh:
            json.dump(results, fh, indent=2)
        print(f'Inference complete. Report saved to {out_json}')
    except Exception as e:
        raise RuntimeError(f"Failed to save results: {e}")
    
    return results

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run deepfake inference on detected faces')
    parser.add_argument('--faces_dir', type=str, default='data/faces', help='Directory containing face images')
    parser.add_argument('--out', type=str, default='results/report.json', help='Output JSON file path')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device to use')
    parser.add_argument('--model', type=str, default='models/best_model.pth', help='Path to trained model')
    args = parser.parse_args()
    
    try:
        infer_faces(args.faces_dir, out_json=args.out, device=args.device, model_path=args.model)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
