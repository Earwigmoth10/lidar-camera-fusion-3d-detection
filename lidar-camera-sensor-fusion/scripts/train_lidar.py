"""Train the lidar model.  Usage: python scripts/train_lidar.py [--config configs/lidar_config.yaml] [--override train.epochs=2]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.cli import train_main

if __name__ == "__main__":
    train_main("configs/lidar_config.yaml", "lidar")
