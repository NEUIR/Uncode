#!/usr/bin/env python3
"""30-second zero-GPU CPU demo for UNCODE (ACL 2026 Oral).

Usage:
    python examples/cpu_demo.py
    python examples/cpu_demo.py --corpus dream
    python examples/cpu_demo.py --save-plot /tmp/uncode_demo.png
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from uncode.demo import main

if __name__ == "__main__":
    raise SystemExit(main())
