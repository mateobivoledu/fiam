import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from setup.check_data_setup import check_data_setup
if __name__ == "__main__":
    check_data_setup()
