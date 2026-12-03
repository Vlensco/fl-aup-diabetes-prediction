import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig,ax=plt.subplots(figsize=(13,8.6)); ax.set_xlim(0,13); ax.set_ylim(0,8.6); ax.axis('off')
def box(x,y,w,h,title,lines,fc,ec,tsize=12.5,sp=0.36):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.12',fc=fc,ec=ec,lw=1.6))
    ax.text(x+w/2,y+h-0.28,title,ha='center',va='top',fontsize=tsize,fontweight='bold',color=ec)
    for i,l in enumerate(lines):
        ax.text(x+0.18,y+h-0.74-i*sp,l,ha='left',va='top',fontsize=10.3)
def arrow(x1,y1,x2,y2,c,lab=None,lx=None,ly=None,ha='center'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=18,lw=2,color=c))
    if lab: ax.text(lx,ly,lab,fontsize=10,color=c,ha=ha,va='center',fontweight='bold')
# server
box(7.35,1.6,5.45,5.0,'Aggregation server',[
 '1. Round 0: global scaler from client',
 '    statistics (n$_k$, Σx, Σx²) only',
 '2. Broadcast θ$^{t-1}$ and clipping bound C$^t$',
 '3. Weighted FedAvg of the protected',
 '    client updates',
 '4. Update C$^{t+1}$ from the aggregated noisy',
 '    clipped fraction (no raw update norms)',
 '5. Validation F1 → best round and threshold',
 '6. RDP accountant → (ε, δ) per hospital',
 '7. Selected model → hospitals for screening'],'#EEF4FB','#1F4E79')
# clients
ys=[5.6,2.95,0.15]
names=['Hospital RS_1','Hospital RS_2','Hospital RS_K']
for y,n in zip(ys,names):
    box(0.15,y,4.3,2.45,n,['Local records (never leave the site)','Local imbalance handling',
        '1 local epoch, Adam, batch 64','Protection before upload: clipping','+ Gaussian noise (AUP or FL-AUP-DP)'],'#F3F8EE','#38761D',tsize=11.5,sp=0.33)
ax.text(2.3,2.78,'⋮',fontsize=22,ha='center',va='center',color='#38761D')
for y in ys:
    yc=y+1.22
    arrow(7.3,yc+0.35,4.55,yc+0.35,'#1F4E79','θ$^{t-1}$, C$^{t}$',5.93,yc+0.58)
    arrow(4.55,yc-0.3,7.3,yc-0.3,'#B45F06',r'$\tilde{\Delta}_k^t,\ \tilde{b}_k^t$',5.93,yc-0.53)
ax.text(6.5,8.45,'Communication in every round t = 1, …, 50',ha='center',fontsize=12,fontweight='bold')
ax.text(6.5,8.15,'server → hospital: global model θ$^{t-1}$ and clipping bound C$^t$     hospital → server: protected update and noisy clipped count',ha='center',fontsize=9.8,color='#444')
ax.text(10.15,0.3,'Only model parameters and noisy aggregate statistics are exchanged;\nraw patient records stay inside each hospital.',
        ha='center',va='center',fontsize=9.2,style='italic',color='#333')
plt.savefig('figs/fig1_architecture.png',dpi=600,bbox_inches='tight'); print('ok')
