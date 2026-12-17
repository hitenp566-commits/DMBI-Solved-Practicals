"""DMBI Winter 2024 practicals: runnable Python reference implementations.
Install: pip install numpy pandas matplotlib scikit-learn mlxtend scipy
Run: python code/dmbi_practicals.py --all
Dataset note: the practical sheet supplies exact data only for Practical 3 and 4.
For Practical 5, 6/7 and 8/9, transparent demonstration datasets are used.
Practical 10 uses sklearn's Iris dataset.
"""
import argparse, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, mean_squared_error, r2_score
from scipy.cluster.hierarchy import linkage, dendrogram

P3 = np.array([10,12,3,6,5,25,17,100,1000,98,11,27,78,33,9,18,23,44,690,200],dtype=float)
P4 = np.array([13,15,16,16,19,20,20,21,22,22,25,25,25,25,30,33,33,35,35,35,35,36,40,45,46,52,70],dtype=float)

def practical3():
    x=P3; mn=x.min(); mx=x.max(); sd=x.std(ddof=0)
    out=pd.DataFrame({'original':x,'minmax_0_1':(x-mn)/(mx-mn),'minmax_neg1_1':-1+2*(x-mn)/(mx-mn),'z_score':(x-x.mean())/sd,'decimal_scaled':x/(10**math.ceil(math.log10(mx+1)))})
    print('\nPRACTICAL 3 - NORMALIZATION'); print('mean=',x.mean(),'population std=',sd); print(out.round(4).to_string(index=False)); out.to_csv('p3_normalization_output.csv',index=False)

def practical4():
    x=np.sort(P4); bins=np.array_split(x,3); rows=[]
    for i,b in enumerate(bins,1):
        mean=b.mean(); med=np.median(b); lo,hi=b[0],b[-1]
        bounds=[lo if abs(v-lo)<=abs(v-hi) else hi for v in b]
        rows.append((i,b.tolist(),mean,med,bounds))
    print('\nPRACTICAL 4 - EQUI-DEPTH BINNING')
    for i,b,m,med,bd in rows: print(f'Bin {i}: {b}\n mean-smoothed={np.round([m]*len(b),2).tolist()}\n median-smoothed={np.round([med]*len(b),2).tolist()}\n boundary-smoothed={bd}')

def practical5():
    # Assumed demonstration dataset because the sheet does not attach one.
    X=np.array([1,2,3,4,5,6,7,8,9,10]).reshape(-1,1); y=np.array([2,4,5,4,5,7,8,9,10,12])
    model=LinearRegression().fit(X,y); pred=model.predict(X)
    print('\nPRACTICAL 5 - LINEAR REGRESSION (demonstration data)')
    print('y = %.4f + %.4f*x'%(model.intercept_,model.coef_[0])); print('predictions=',np.round(pred,3)); print('MSE=',round(mean_squared_error(y,pred),4),'R2=',round(r2_score(y,pred),4))
    plt.scatter(X,y,label='observed'); plt.plot(X,pred,label='fitted'); plt.xlabel('X'); plt.ylabel('Y'); plt.title('Simple Linear Regression'); plt.legend(); plt.tight_layout(); plt.savefig('p5_linear_regression.png'); plt.close()

TRANSACTIONS=[['bread','milk'],['bread','diaper','beer','eggs'],['milk','diaper','beer','cola'],['bread','milk','diaper','beer'],['bread','milk','diaper','cola'],['bread','milk','beer'],['diaper','beer'],['bread','milk','diaper','beer']]
def apriori(trans,min_support=.25,min_conf=.6):
    n=len(trans); items=sorted(set(i for t in trans for i in t)); L={frozenset([i]):sum(i in t for t in trans) for i in items}; L={k:v for k,v in L.items() if v/n>=min_support}; allfreq=dict(L); k=2
    while L:
        prev=list(L); cand=set()
        for a in prev:
            for b in prev:
                u=a|b
                if len(u)==k and all(frozenset(s) in L for s in __import__('itertools').combinations(u,k-1)): cand.add(u)
        counts={c:sum(c.issubset(t) for t in map(set,trans)) for c in cand}; L={c:v for c,v in counts.items() if v/n>=min_support}; allfreq.update(L); k+=1
    rules=[]
    for itemset,count in allfreq.items():
        if len(itemset)<2: continue
        for r in range(1,len(itemset)):
            for ant_tuple in __import__('itertools').combinations(itemset,r):
                ant=frozenset(ant_tuple); cons=itemset-ant; conf=count/allfreq[ant]
                if conf>=min_conf: rules.append((sorted(ant),sorted(cons),count/n,conf))
    return allfreq,rules

def practical6():
    f,r=apriori(TRANSACTIONS,.25,.6); print('\nPRACTICAL 6 - APRIORI (assumed sample retail transactions; min support 25%, confidence 60%)')
    for s,c in sorted(f.items(),key=lambda z:(len(z[0]),sorted(z[0]))): print(sorted(s),c,'support=',round(c/len(TRANSACTIONS),3))
    print('Rules:'); [print(a,'=>',b,'support=',round(s,3),'confidence=',round(cf,3)) for a,b,s,cf in r]

def practical7():
    # FP-Growth through mlxtend; install mlxtend. Same transparent sample transactions as P6.
    try:
        from mlxtend.preprocessing import TransactionEncoder
        from mlxtend.frequent_patterns import fpgrowth, association_rules
    except ImportError:
        print('\nPRACTICAL 7: install mlxtend first: pip install mlxtend'); return
    te=TransactionEncoder(); arr=te.fit(TRANSACTIONS).transform(TRANSACTIONS); df=pd.DataFrame(arr,columns=te.columns_)
    freq=fpgrowth(df,min_support=.25,use_colnames=True); rules=association_rules(freq,metric='confidence',min_threshold=.6)
    print('\nPRACTICAL 7 - FP-GROWTH (same assumed transactions; min support 25%, confidence 60%)'); print(freq.to_string(index=False)); print(rules[['antecedents','consequents','support','confidence','lift']].to_string(index=False))

def practical8():
    x=np.array([[2],[3],[6],[8],[9],[15],[18],[22]],float); model=KMeans(n_clusters=3,random_state=42,n_init=10).fit(x)
    print('\nPRACTICAL 8 - K-MEANS on {2,3,6,8,9,15,18,22}');
    for k in range(3): print('cluster',k+1, x[model.labels_==k].ravel().astype(int).tolist(),'centroid=',round(model.cluster_centers_[k,0],3))

def practical9():
    # PAM: exhaustive swap-based medoid optimization on a small 1-D example.
    x=np.array([2,3,6,8,9,15,18,22],float); k=3; med=np.array([2.,9.,18.])
    def assign(m):
        d=np.abs(x[:,None]-m[None,:]); return d.argmin(1),d.min(1).sum()
    changed=True
    while changed:
        changed=False; labels,cost=assign(med); best=(cost,med.copy())
        for j in range(k):
            for cand in x:
                if cand in med: continue
                trial=med.copy(); trial[j]=cand; _,c=assign(trial)
                if c<best[0]: best=(c,trial)
        if best[0]<cost: med=best[1]; changed=True
    labels,cost=assign(med)
    print('\nPRACTICAL 9 - K-MEDOIDS (PAM-style swaps)');
    for m in med: print('medoid',m,'cluster',x[labels==np.where(med==m)[0][0]].astype(int).tolist())
    print('total absolute-distance cost=',cost)

def practical10():
    iris=load_iris(); X=StandardScaler().fit_transform(iris.data); model=AgglomerativeClustering(n_clusters=3,linkage='ward').fit(X)
    print('\nPRACTICAL 10 - HIERARCHICAL CLUSTERING (Iris, standardized features, Ward linkage)')
    print('cluster sizes=',np.bincount(model.labels_)); print('silhouette=',round(silhouette_score(X,model.labels_),4))
    Z=linkage(X,method='ward'); plt.figure(figsize=(12,5)); dendrogram(Z,no_labels=True); plt.title('Iris Hierarchical Clustering Dendrogram (Ward)'); plt.xlabel('Samples'); plt.ylabel('Ward distance'); plt.tight_layout(); plt.savefig('p10_iris_dendrogram.png'); plt.close()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--all',action='store_true'); ap.add_argument('--practical',type=int); a=ap.parse_args()
    funcs={3:practical3,4:practical4,5:practical5,6:practical6,7:practical7,8:practical8,9:practical9,10:practical10}
    if a.all:
        for f in funcs.values(): f()
    elif a.practical in funcs: funcs[a.practical]()
    else: print('Run --all or --practical 3..10. Practicals 1 and 2 are documented in the website/README.')
if __name__=='__main__': main()
