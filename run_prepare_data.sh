#!/bin/bash
echo "Preparing training data from videos..."
echo ""
echo "Make sure you have:"
echo "  - Real videos in: data/raw_videos/real/"
echo "  - Fake videos in: data/raw_videos/fake/"
echo ""
python src/prepare_training_data.py --real_videos data/raw_videos/real --fake_videos data/raw_videos/fake
