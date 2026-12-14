"""Run the CPU MuJoCo deployment without importing the Isaac training stack."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2sim.runtime import main

if __name__ == '__main__':
    main()
