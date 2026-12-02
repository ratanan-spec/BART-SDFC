#!/usr/bin/env python3
"""Plot archived first-lag BART-SDFC reference outputs; no MCMC fitting required.

These are visualization reconstructions from the CSV outputs. They need not be
pixel-identical to the archived publication figures.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from verify_package import ROOT, FOODS

R=ROOT/'reproducibility_code/bart_sdfc_rerun_outputs'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'generated_figures')
    parser.add_argument('--h',type=float,default=0.05)
    parser.add_argument('--cap',type=float,default=0.98)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    tbl=pd.read_csv(R/'statewise_connectedness_posterior_summary.csv',parse_dates=['date'])
    selected=tbl[np.isclose(tbl['h'],args.h)&np.isclose(tbl['stability_cap'],args.cap)]
    if len(selected)!=429:raise ValueError('Expected one 429-row baseline sensitivity slice')
    plt.figure(figsize=(10,4.5))
    plt.plot(selected['date'],selected['TCI_mean'],label='Posterior mean',linewidth=1)
    plt.fill_between(selected['date'],selected['TCI_q025'],selected['TCI_q975'],alpha=.18,label='95% conditional posterior interval')
    plt.ylabel('TCI (%)');plt.xlabel('Month');plt.title('Frozen first-lag BART-SDFC TCI')
    plt.legend(loc='upper right',fontsize=8);plt.tight_layout()
    plt.savefig(args.output/'bart_sdfc_tci_reference.png',dpi=180);plt.close()
    fig,ax=plt.subplots(figsize=(10,5))
    for f in FOODS:
        ax.plot(selected['date'],selected[f'NET_{f}_mean'],label=f,linewidth=.8)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set(xlabel='Month',ylabel='NET (percentage points)',title='Frozen first-lag BART-SDFC posterior mean NET')
    ax.legend(ncol=3,fontsize=7);fig.tight_layout()
    fig.savefig(args.output/'bart_sdfc_net_reference.png',dpi=180);plt.close(fig)
    inc=pd.read_csv(R/'table_bart_variable_inclusion_rerun.csv')
    mat=inc.pivot(index='Predictor',columns='Response',values='Inclusion share')
    fig,ax=plt.subplots(figsize=(8,5))
    im=ax.imshow(mat.to_numpy(),cmap='Greys',aspect='auto')
    ax.set_xticks(np.arange(len(mat.columns)),mat.columns,rotation=45,ha='right',fontsize=8)
    ax.set_yticks(np.arange(len(mat.index)),mat.index,fontsize=7)
    fig.colorbar(im,ax=ax,label='Split usage fraction')
    fig.tight_layout();fig.savefig(args.output/'bart_sdfc_split_usage_reference.png',dpi=180);plt.close(fig)
    print('Created three reference visualizations in',args.output)

if __name__=='__main__':main()
