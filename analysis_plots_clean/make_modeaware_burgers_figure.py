import json
from pathlib import Path
import matplotlib.pyplot as plt
p=Path(__file__).with_name('modeaware_burgers_test_summary.json'); d=json.loads(p.read_text(encoding='utf-8')); models=d['models']
labels=['PG time-gated\n(previous)','PG mode-aware\n(latest)','FNO\n(fixed IC)']; colors=['#94a3b8','#2563eb','#f59e0b']
fig,axes=plt.subplots(1,2,figsize=(11,4.6),constrained_layout=True)
for ax,i,title,ylabel in [(axes[0],0,'Held-out prediction error','Mean relative L2'),(axes[1],1,'Held-out physics residual','PDE residual RMS')]:
 vals=[m['metrics']['mean'][i] for m in models]; errs=[m['metrics']['sd'][i] for m in models]
 bars=ax.bar(range(3),vals,yerr=errs,capsize=4,color=colors,edgecolor='#334155',linewidth=.6)
 ax.set_xticks(range(3),labels);ax.set_ylabel(ylabel);ax.set_title(title);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
 for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height(),f'{v:.6f}',ha='center',va='bottom',fontsize=8)
fig.suptitle('Burgers nu=0.1 | 1,000 held-out examples | mean +/- SD',fontsize=11)
fig.text(.5,-.015,'PG seeds share a frozen trunk; FNO checkpoints are independent. Lower is better; not equal-budget retraining.',ha='center',fontsize=8,color='#475569')
out=p.with_name('modeaware_burgers_test_comparison.png');fig.savefig(out,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig);print(out)
