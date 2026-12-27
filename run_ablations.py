"""Exploratory ablations: Amazon, seed 0, same 60-update maximum as main runs."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
if __name__=='__main__':
    for variant in ['random_mask','no_position']:
        subprocess.run([sys.executable,str(root/'run_experiments.py'),
            '--models','GFormer','--datasets','Grocery_and_Gourmet_Food',
            '--seeds','0','--epochs','60','--ablation',variant,
            '--out',str(root/'experiments/ablation')],check=True)
