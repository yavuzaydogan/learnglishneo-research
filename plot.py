import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MultipleLocator
import pandas as pd
d=pd.read_csv('results.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4.25),sharey=True)
fig.subplots_adjust(left=.26,right=.975,top=.82,bottom=.14,wspace=.2)
for ax,key,xmax in zip(axes,['mae','rmse'],[.239,.369]):
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dae2eb')
    ax.set_xlim(0,xmax)
    ax.barh(range(5),d[key],height=.54,color=['#8796a5','#244e76','#00766d','#719ac1','#62b3a2'])
    ax.set_yticks(range(5),['Eğitim ortalaması','Ridge','Sadeleştirilmiş HLR','Ridge (geçmişsiz)','HLR (geçmişsiz)'])
    ax.axhline(2.5,lw=1,color='#a2aab4',ls=':')
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.1f}'.replace('.',',')))
    ax.tick_params(length=0,pad=7,labelsize=12)
    ax.set_title(key.upper(),fontsize=16,fontweight='bold',loc='left',color='#183450',pad=12)
    for j,v in enumerate(d[key]):ax.text(v+.009*xmax,j,f'{v:.4f}'.replace('.',','),va='center',fontsize=11,fontweight='bold' if v==d[key].min() else 'normal')
    for edge in ax.spines.values():edge.set_visible(False)
axes[0].invert_yaxis()
plt.savefig('Sekil_4_1_Tahmin_Hatalari.png',dpi=330,bbox_inches='tight',pad_inches=.15)