import os
import sys
from pathlib import Path

GOLF = Path(__file__).resolve().parents[1]
for p in (GOLF, GOLF.parent / "agent", GOLF.parent / "packer"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ["WSCOPE_GOLF_NOAPP"] = "1"
