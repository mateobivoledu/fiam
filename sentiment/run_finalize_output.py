import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scripts.finalize_output import create_final_output
if __name__ == "__main__":
    create_final_output()
