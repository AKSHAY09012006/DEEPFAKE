import os
from pathlib import Path

print("=" * 60)
print("MODEL STATUS CHECK")
print("=" * 60)

# Check for model files
models_dir = Path('models')
if models_dir.exists():
    model_files = list(models_dir.glob('*.pth'))
    if model_files:
        print("\n✅ TRAINED MODELS FOUND:")
        for mf in model_files:
            size_mb = mf.stat().st_size / (1024 * 1024)
            print(f"   - {mf.name} ({size_mb:.2f} MB)")
    else:
        print("\n❌ NO TRAINED MODELS FOUND")
        print("   Models directory exists but is empty")
else:
    print("\n❌ MODELS DIRECTORY NOT FOUND")
    print("   Model has not been trained yet")

# Check for training data
data_dir = Path('data')
train_real = data_dir / 'train' / 'real'
train_fake = data_dir / 'train' / 'fake'
val_real = data_dir / 'val' / 'real'
val_fake = data_dir / 'val' / 'fake'

print("\n" + "=" * 60)
print("TRAINING DATA STATUS")
print("=" * 60)

if train_real.exists():
    train_real_count = len(list(train_real.glob('*.jpg'))) + len(list(train_real.glob('*.png')))
    print(f"\n✅ Training Real: {train_real_count} images")
else:
    print("\n❌ Training Real: No data found")

if train_fake.exists():
    train_fake_count = len(list(train_fake.glob('*.jpg'))) + len(list(train_fake.glob('*.png')))
    print(f"✅ Training Fake: {train_fake_count} images")
else:
    print("❌ Training Fake: No data found")

if val_real.exists():
    val_real_count = len(list(val_real.glob('*.jpg'))) + len(list(val_real.glob('*.png')))
    print(f"✅ Validation Real: {val_real_count} images")
else:
    print("❌ Validation Real: No data found")

if val_fake.exists():
    val_fake_count = len(list(val_fake.glob('*.jpg'))) + len(list(val_fake.glob('*.png')))
    print(f"✅ Validation Fake: {val_fake_count} images")
else:
    print("❌ Validation Fake: No data found")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

if model_files and train_real.exists() and train_fake.exists():
    print("✅ Model is trained and ready to use!")
else:
    print("❌ Model needs training:")
    if not (train_real.exists() and train_fake.exists()):
        print("   1. Prepare training data first")
    if not model_files:
        print("   2. Run training script after data is ready")
print("=" * 60)
