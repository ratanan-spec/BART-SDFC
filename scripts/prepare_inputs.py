#!/usr/bin/env python3
"""Optional, *source-vintage-dependent* reconstruction of monthly model input.

Requires a locally downloaded World Bank Pink Sheet monthly workbook and an
ONI whitespace table with columns YR, SEAS, ANOM. It never fetches the web or
silently fills missing months. This helper was prepared for replication and
is NOT claimed to be the archived 2026-11-03 data-creation command.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

FOODS=['Maize','Wheat, US HRW','Rice, Thai 5%','Soybeans','Soybean meal']
STATES=['Crude oil, average','Fertilizers','ONI']
MONTH={'DJF':1,'JFM':2,'FMA':3,'MAM':4,'AMJ':5,'MJJ':6,'JJA':7,'JAS':8,'ASO':9,'SON':10,'OND':11,'NDJ':12}

def dates_from_period(values):
    clean=values.astype(str).str.strip().str.replace('M','-',regex=False)
    return pd.PeriodIndex(clean,freq='M').to_timestamp('M')

def price_series(path):
    prices=pd.read_excel(path,sheet_name='Monthly Prices',header=4)
    prices.columns=[str(c).strip() for c in prices.columns]
    prices=prices.rename(columns={prices.columns[0]:'period'})
    prices['date']=dates_from_period(prices['period'])
    prices=prices.set_index('date')
    needed=FOODS+['Crude oil, average']
    missing=[x for x in needed if x not in prices.columns]
    if missing:raise ValueError(f'Missing World Bank price series {missing}')
    for c in needed:prices[c]=pd.to_numeric(prices[c],errors='coerce')
    raw=pd.read_excel(path,sheet_name='Monthly Indices',header=None)
    idx=raw.iloc[9:,[0,13]].copy();idx.columns=['period','Fertilizers']
    idx['date']=dates_from_period(idx['period'])
    idx=idx.set_index('date')
    idx['Fertilizers']=pd.to_numeric(idx['Fertilizers'],errors='coerce')
    merged=prices[needed].join(idx[['Fertilizers']],how='left')
    merged=merged.loc[~merged.index.isna()].sort_index()
    return merged

def oni_series(path):
    oni=pd.read_csv(path,sep=r'\s+',comment='#')
    expected=['YR','SEAS','ANOM']
    if not set(expected).issubset(oni.columns):raise ValueError('ONI needs columns: YR SEAS ANOM')
    oni['month']=oni['SEAS'].map(MONTH)
    if oni['month'].isna().any():raise ValueError('Unknown ONI three-month season label')
    oni['date']=pd.to_datetime(dict(year=oni['YR'].astype(int),month=oni['month'].astype(int),day=1))+pd.offsets.MonthEnd(0)
    if oni['date'].duplicated().any():raise ValueError('Repeated central-month ONI dates')
    return oni.set_index('date')[['ANOM']].rename(columns={'ANOM':'ONI'})

def build(wb,oni):
    joined=price_series(wb).join(oni_series(oni),how='left').sort_index()
    levels=joined.loc['1990-01-31':'2025-12-31',FOODS+STATES]
    months=pd.date_range('1990-01-31','2025-12-31',freq='ME')
    if not levels.index.equals(months):
        raise ValueError(f'Expected 432 month-ends, obtained {len(levels)}. No interpolation allowed.')
    if levels.isna().any().any():raise ValueError('Missing input levels; refuse interpolation')
    if (levels[FOODS+STATES[:2]]<=0).any().any():raise ValueError('Nonpositive price level')
    logchg=100*np.log(levels[FOODS+STATES[:2]]).diff()
    out=logchg.join(levels[['ONI']]).iloc[1:]
    if out.shape!=(431,8) or out.isna().any().any():raise ValueError('Model output incomplete')
    return out.reset_index().rename(columns={'index':'date'})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--world-bank-xlsx',required=True,type=Path)
    ap.add_argument('--oni-txt',required=True,type=Path)
    ap.add_argument('--out',default='generated_data/model_data_1990_2025.csv',type=Path)
    ap.add_argument('--compare-with',type=Path,help='Optional archived processed CSV to check source vintage')
    args=ap.parse_args()
    df=build(args.world_bank_xlsx,args.oni_txt)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f'Refuse to overwrite existing source data: {args.out}; choose a new --out path')
    df.to_csv(args.out,index=False)
    print('Wrote',args.out,'rows',len(df))
    if args.compare_with:
        old=pd.read_csv(args.compare_with)
        assert df.shape==old.shape
        cols=[c for c in df.columns if c!='date']
        print('Max model-column absolute difference:',np.max(np.abs(df[cols].to_numpy()-old[cols].to_numpy())))
