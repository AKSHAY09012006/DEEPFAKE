
Creating a training script and updating the model:

```python:src/train.py
"""
Deepfake Detection Model Training Script
Trains a CNN model to classify real vs fake faces
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
import glob
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
import argparse
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class DeepfakeDataset(Dataset):
    """Dataset for loading real and fake face images"""
    def __init__(self, data_dir, transform=None, split='train'):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.split = split
        
        # Expected structure: data/train/real/ and data/train/fake/
        #                   data/val/real/ and data/val/fake/
        real_dir = self.data_dir / split / 'real'
        fake_dir = self.data_dir / split / 'fake'
        
        # Load real images
        real_images = []
        if real_dir.exists():
            real_images = list(real_dir.glob('*.jpg')) + list(real_dir.glob('*.png'))
        
        # Load fake images
        fake_images = []
        if fake_dir.exists():
            fake_images = list(fake_dir.glob('*.jpg')) + list(fake_dir.glob('*.png'))
        
        # Create labels: 0 = real, 1 = fake
        self.images = real_images + fake_images
        self.labels = [0] * len(real_images) + [1] * len(fake_images)
        
        print(f"Loaded {len(real_images)} real and {len(fake_images)} fake images for {split}")
        
        if len(self.images) == 0:
            raise ValueError(f"No images found in {data_dir}/{split}/")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a black image if loading fails
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class DeepfakeModel(nn.Module):
    """Deepfake detection model using EfficientNet"""
    def __init__(self, num_classes=1, pretrained=True):
        super(DeepfakeModel, self).__init__()
        # Use EfficientNet-B0 for better accuracy
        try:
            from torchvision.models import efficientnet_b0
            self.backbone = efficientnet_b0(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(num_features, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes)
            )
        except:
            # Fallback to ResNet50 if EfficientNet not available
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(num_features, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes)
            )
    
    def forward(self, x):
        return self.backbone(x)

def get_transforms(is_train=True):
    """Get data augmentation transforms"""
    if is_train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        preds = (torch.sigmoid(outputs) > 0.5).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = running_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy

def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validating'):
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            preds = (torch.sigmoid(outputs) > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = running_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return avg_loss, accuracy, precision, recall, f1

def train(model, train_loader, val_loader, num_epochs, device, save_dir='models'):
    """Main training loop"""
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience = 5
    patience_counter = 0
    
    os.makedirs(save_dir, exist_ok=True)
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    print(f"\n{'='*60}")
    print(f"Starting training for {num_epochs} epochs")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc, val_precision, val_recall, val_f1 = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        print(f"Val Precision: {val_precision:.4f} | Val Recall: {val_recall:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            
            model_path = os.path.join(save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'history': history
            }, model_path)
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    # Save final model
    final_model_path = os.path.join(save_dir, 'final_model.pth')
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history
    }, final_model_path)
    
    # Save training history
    history_path = os.path.join(save_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Models saved to: {save_dir}")
    print(f"{'='*60}\n")
    
    return history

def main():
    parser = argparse.ArgumentParser(description='Train deepfake detection model')
    parser.add_argument('--data_dir', type=str, default='data', help='Root directory containing train/val folders')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--save_dir', type=str, default='models', help='Directory to save models')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    args = parser.parse_args()
    
    print(f"Using device: {args.device}")
    
    # Create datasets
    train_dataset = DeepfakeDataset(args.data_dir, transform=get_transforms(is_train=True), split='train')
    val_dataset = DeepfakeDataset(args.data_dir, transform=get_transforms(is_train=False), split='val')
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )
    
    # Create model
    model = DeepfakeModel(pretrained=True)
    model = model.to(args.device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # Train
    history = train(model, train_loader, val_loader, args.num_epochs, args.device, args.save_dir)
    
    print("Training finished successfully!")

if __name__ == '__main__':
    main()
```

Update `inference.py` to load the trained model:

```python:src/inference.py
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
```

Create a data organization README:

```markdown:data/README_TRAINING.md
# Training Data Organization

## Quick Start

### Option 1: Automatic Organization from Videos

1. **Organize your videos:**
   