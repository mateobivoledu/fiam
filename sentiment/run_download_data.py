import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from setup.download_from_gdrive import download_all_preconfigured
if __name__ == "__main__":
    download_all_preconfigured()
