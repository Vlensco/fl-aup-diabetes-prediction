import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans'})
H=6.5
fig,ax=plt.subplots(figsize=(12,H)); ax.set_xlim(0,12); ax.set_ylim(0,H); ax.axis('off')
G='#3a7d1e'; GF='#f1f7ec'; B='#1f4e79'; BF='#edf3fb'; O='#b35c00'
def cont(x,y,w,h,ec,fc,title):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.12',fc=fc,ec=ec,lw=1.8,ls='--'))
    ax.text(x+0.15,y+h-0.12,title,color=ec,fontsize=14,fontweight='bold',va='top')
def stage(x,y,w,h,num,title,lines,ec):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.08',fc='white',ec=ec,lw=1.6))
    ax.text(x+w/2,y+h-0.12,f'({num}) {title}',ha='center',va='top',fontsize=12.3,fontweight='bold',color=ec)
    for i,l in enumerate(lines):
        ax.text(x+0.1,y+h-0.58-i*0.37,l,ha='left',va='top',fontsize=12.5)
def arr(x1,y1,x2,y2,c,lw=2.4):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color=c,lw=lw,mutation_scale=18))
cont(0.05,3.45,11.9,3.0,G,GF,'Hospital k = 1, …, K  (patient records never leave the site)')
w=2.78; y=3.55; h=2.5; xs=[0.15,3.12,6.09,9.06]
stage(xs[0],y,w,h,1,'Preprocessing',['dedup, 70:10:20 split','share n$_k$, Σx, Σx² only','fed. z-score  (1)–(2)','one-hot, x ∈ R$^{15}$  (3)','SMOTE/weights (7)–(8)'],G)
stage(xs[1],y,w,h,2,'Local training',['receive θ$^{t-1}$, C$^{t}$','MLP 15-64-32-1','Eqs. (10)–(12)','Adam, B = 64 (13)–(14)','one local epoch'],G)
stage(xs[2],y,w,h,3,'Adaptive clipping',['AUP: clip Δ$_k$ to C$^t$','      Eqs. (15)–(16)','DP: clip each g$_i$ to C$^t$','      Eq. (20)','count ‖g$_i$‖ ≤ C$^t$'],G)
stage(xs[3],y,w,h,4,'Perturbation',['AUP: + N(0, (zC$^t$/n$_k$)²)','      Eq. (17)','DP: + N(0, σ$_Δ^2$C$^{t2}$)','      Eqs. (20), (23)','noisy count c$_k$  (21)'],G)
for i in range(3): arr(xs[i]+w+0.02,y+h/2,xs[i+1]-0.02,y+h/2,G)
cont(0.05,0.05,11.9,2.75,B,BF,'Aggregation server')
ys=0.15; hs=2.2; w2=3.78; xs2=[0.15,4.11,8.07]
stage(xs2[2],ys,w2,hs,5,'Global aggregation',['θ$^t$ = θ$^{t-1}$ + Σ(n$_k$/n)Δ̃$_k^t$  (18)','AUP: C$^{t+1}$ from q$_{0.8}$  (19)','DP: C$^{t+1}$ from b̃$^t$  (21)–(22)','baselines  (25)–(27)'],B)
stage(xs2[1],ys,w2,hs,6,'Privacy accounting',['RDP, sampled Gaussian  (24)','R·T$_k$ steps per hospital','→ (ε$_k$, δ = 10$^{-5}$)','federation: ε = max$_k$ ε$_k$'],B)
stage(xs2[0],ys,w2,hs,7,'Model evaluation',['best round, τ on val.  (28)–(29)','Sens, Spec, F1, MCC  (30)–(32)','ECE (33), MIA (34), attacks','10 seeds, TOST (35); NHANES'],B)
arr(xs2[2]-0.02,ys+hs/2,xs2[1]+w2+0.02,ys+hs/2,B); arr(xs2[1]-0.02,ys+hs/2,xs2[0]+w2+0.02,ys+hs/2,B)
arr(10.45,3.53,10.45,2.82,O,2.8); ax.text(10.3,3.13,'upload Δ̃$_k^t$, c$_k^t$',color=O,fontsize=12.5,fontweight='bold',va='center',ha='right')
arr(4.5,2.82,4.5,3.53,B,2.8); ax.text(4.65,3.13,'broadcast θ$^t$, C$^{t+1}$',color=B,fontsize=12.5,fontweight='bold',ha='left',va='center')
ax.text(1.9,3.13,'repeat t = 1, …, R = 50',fontsize=12,style='italic',color='#333',ha='center',va='center')
plt.savefig('figs/fig1_architecture.png',dpi=300,bbox_inches='tight',pad_inches=0.03); print('ok')
