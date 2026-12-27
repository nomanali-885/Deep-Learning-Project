"""Run the predict function on every image in a folder (use 5 NEW photos not seen in training).
Usage: python test_local.py path/to/folder"""
import sys
from pathlib import Path
from PIL import Image
from app import predict

for p in sorted(Path(sys.argv[1]).glob("*")):
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        labels, _, msg = predict(Image.open(p))
        print(f"{p.name:30s} {msg}")
