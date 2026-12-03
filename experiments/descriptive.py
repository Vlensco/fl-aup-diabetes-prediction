import numpy as np, pandas as pd
from scipy import stats
import fldata
df,_=fldata.load_raw(); (Xtr,ytr),(Xva,yva),(Xte,yte)=fldata.split(df)
parts=fldata.partition_label2(ytr)
tr=Xtr.copy(); tr['diabetes']=ytr
groups={'Full dataset (deduplicated)':df,'Training partition':tr,'RS_01':tr.iloc[parts[0]],'RS_02':tr.iloc[parts[1]]}
def smd_cont(a,b): return (a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)
def smd_bin(p1,p2): return (p1-p2)/np.sqrt((p1*(1-p1)+p2*(1-p2))/2)
rows=[]
a,b=groups['RS_01'],groups['RS_02']
for v,lab in [('age','Age, years'),('bmi','BMI, kg/m2'),('HbA1c_level','HbA1c, %'),('blood_glucose_level','Blood glucose, mg/dL')]:
    r={'Variable':lab+' (mean ± SD)'}
    for g,x in groups.items(): r[g]=f"{x[v].mean():.2f} ± {x[v].std():.2f}"
    r['p (RS_01 vs RS_02)']=stats.mannwhitneyu(a[v],b[v]).pvalue; r['SMD']=smd_cont(a[v],b[v]); rows.append(r)
def binrow(lab,f):
    r={'Variable':lab+' (%)'}
    for g,x in groups.items(): r[g]=f"{100*f(x).mean():.2f}"
    ca,cb=f(a).sum(),f(b).sum()
    r['p (RS_01 vs RS_02)']=stats.chi2_contingency([[ca,len(a)-ca],[cb,len(b)-cb]])[1]
    r['SMD']=smd_bin(f(a).mean(),f(b).mean()); rows.append(r)
binrow('Female',lambda x:x.gender=='Female'); binrow('Hypertension',lambda x:x.hypertension==1)
binrow('Heart disease',lambda x:x.heart_disease==1)
for s in fldata.SMOKING: binrow(f'Smoking: {s}',lambda x,s=s:x.smoking_history==s)
binrow('Diabetes prevalence',lambda x:x.diabetes==1)
r={'Variable':'n'}; [r.__setitem__(g,f"{len(x):,}") for g,x in groups.items()]; rows.insert(0,r)
T=pd.DataFrame(rows); T.to_csv('tables/descriptive.csv',index=False)
pd.set_option('display.width',250); print(T.to_string())
# within-class comparison: does heterogeneity go beyond the label?
print('\nWithin-class SMD RS_01 vs RS_02:')
for c in (0,1):
    aa,bb=a[a.diabetes==c],b[b.diabetes==c]
    print(c,{v:round(smd_cont(aa[v],bb[v]),3) for v in ['age','bmi','HbA1c_level','blood_glucose_level']})
