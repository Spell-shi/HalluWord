from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from halluword.entrypoints import run_method

if __name__=='__main__':run_method('omniprobe')
