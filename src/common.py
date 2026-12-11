"""Leakage-aware SNP selection on shared 60/20/20 splits.
All MI, imputation and QC use train only. Validation chooses additions and K.
Test is accessed only after selected panels are frozen to JSON.
"""
from pathlib import Path
import argparse,json,time,os
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import mutual_info_score,accuracy_score,f1_score,confusion_matrix
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
ROOT=Path(__file__).resolve().parents[1]
BUDGETS=[5,10,15,20,30]
PARAMS=dict(n_estimators=80,max_depth=3,learning_rate=0.08,subsample=1.0,colsample_bytree=1.0,reg_lambda=1.0,objective='multi:softprob',eval_metric='mlogloss',tree_method='hist',n_jobs=1)

def fit_qc(x):
    missing=np.mean(np.isnan(x),axis=0)
    means=np.nanmean(x,axis=0)/2
    maf=np.minimum(means,1-means)
    keep=(missing<=.05)&(maf>=.01)&(np.nanvar(x,axis=0)>0)
    imputer=SimpleImputer(strategy='most_frequent').fit(x[:,keep])
    return keep,imputer,missing,maf

def information(x,y):
    d=x.shape[1];mi=np.array([mutual_info_score(x[:,j],y) for j in range(d)])
    red=np.zeros((d,d));pairs=[]
    for i in range(d):
        for j in range(i+1,d):
            red[i,j]=red[j,i]=mutual_info_score(x[:,i],x[:,j])
            joint=mutual_info_score(3*x[:,i]+x[:,j],y)
            pairs.append((i,j,joint-max(mi[i],mi[j]),joint))
    pairs.sort(key=lambda p:(-p[2],p[0],p[1]))
    return mi,red,pairs

def mrmr(mi,red):
    selected=[];remaining=set(range(len(mi)))
    while remaining:
        j=max(sorted(remaining),key=lambda j:mi[j]-(red[j,selected].mean() if selected else 0))
        selected.append(j);remaining.remove(j)
    return selected

def wilson(k,n):
    z=1.95996398454;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(center-half),float(center+half)

