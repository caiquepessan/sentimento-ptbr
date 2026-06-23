import sys
from pathlib import Path

# Garante que train/predict/app sejam importaveis nos testes
sys.path.insert(0, str(Path(__file__).resolve().parent))
