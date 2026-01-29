import sys
import json
import torch

print("=" * 50)
print("iLRM Setup Verification")
print("=" * 50)

# 1. Check PyTorch and CUDA
print("\n[1] PyTorch and CUDA:")
print(f"    PyTorch: {torch.__version__}")
print(f"    CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    CUDA version: {torch.version.cuda}")
    print(f"    GPU: {torch.cuda.get_device_name(0)}")

# 2. Check dataset
print("\n[2] Dataset:")
data_path = "D:/jttzz/py/iLRM/data/re10k/re10k_subset/train/index.json"
try:
    with open(data_path) as f:
        index = json.load(f)
    print(f"    Train scenes: {len(index)}")

    chunk = torch.load("D:/jttzz/py/iLRM/data/re10k/re10k_subset/train/000000.torch")
    print(f"    Chunk 0 samples: {len(chunk)}")
    print("    Dataset: OK")
except Exception as e:
    print(f"    Dataset error: {e}")

# 3. Check module imports
print("\n[3] Module imports:")
try:
    sys.path.insert(0, "D:/jttzz/py/iLRM")
    from src.model.encoder import get_encoder
    from src.dataset.data_module import DataModule
    print("    Encoder: OK")
    print("    DataModule: OK")
except Exception as e:
    print(f"    Import error: {e}")

print("\n" + "=" * 50)
print("Verification complete!")
print("=" * 50)
