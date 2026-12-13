"""Train the camera model.  Usage: python scripts/train_camera.py [--config configs/camera_config.yaml] [--override train.epochs=2]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.cli import train_main

if __name__ == "__main__":
    train_main("configs/camera_config.yaml", "camera")
