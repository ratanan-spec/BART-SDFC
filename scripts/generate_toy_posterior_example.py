"""Synthetic code smoke data only. NOT fitted BART or agricultural empirical evidence."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
path=Path(a.out)
if path.exists():raise FileExistsError(path)
rng=np.random.default_rng(24112026)
arr=rng.normal(0,.025,size=(4,5,4,5,5))
arr+=.15*np.eye(5)[None,None,None,:,:]
lag2=rng.normal(0,.012,size=arr.shape)
np.savez_compressed(path,lag1=arr,lag2=lag2,Sigma=np.eye(5),state_indices=np.array([45,90,180,240]))
print('Toy example ONLY:',path)
