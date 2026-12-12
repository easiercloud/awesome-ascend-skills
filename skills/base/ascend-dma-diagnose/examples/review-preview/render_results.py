#!/usr/bin/env python3
"""Render the public, rounded input CSV only; never reads machine evidence.

Optional figure-generation dependency: matplotlib. Not used by the DMA runner.
"""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

parser=argparse.ArgumentParser(description="重画公开的中文归一化结果图，不读取机器原始数据")
parser.add_argument('--font',type=Path,help='可选：已有中文字体文件')
args=parser.parse_args()
if args.font:
    font_manager.fontManager.addfont(str(args.font))
    font_name=font_manager.FontProperties(fname=str(args.font)).get_name()
else:
    available={item.name for item in font_manager.fontManager.ttflist}
    candidates=['Noto Sans CJK SC','Source Han Sans SC','PingFang SC','Microsoft YaHei','SimHei','Arial Unicode MS','Hiragino Sans GB','Songti SC']
    font_name=next((name for name in candidates if name in available),None)
    if font_name is None:
        raise RuntimeError('未找到中文字体；请用 --font 指定已有中文字体文件后重画。')
out=Path(__file__).resolve().parent
with (out/'normalized-results.csv').open(newline='',encoding='utf-8') as stream:
    rows=list(csv.DictReader(stream))
directions=['H2D','D2H','H2D+D2H']; memories=['pinned','pageable']
values={(r['memory'],r['direction']):float(r['relative_bandwidth']) for r in rows}
assert set(values)=={(m,d) for m in memories for d in directions}
plt.rcParams.update({'font.family':font_name,'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(11.2,6.2)); fig.patch.set_facecolor('#f5f8fc');ax.set_facecolor('#f5f8fc')
colors=['#087f8c','#eea247'];positions=list(range(3));width=.30
for index,memory in enumerate(memories):
    rates=[values[memory,d] for d in directions]
    bars=ax.bar([x+(index-.5)*width for x in positions],rates,width=width,label={'pinned':'pinned（锁页内存）','pageable':'pageable（可分页内存）'}[memory],color=colors[index],zorder=3)
    for bar,value in zip(bars,rates):
        ax.text(bar.get_x()+bar.get_width()/2,value+.035,f'{value:.2f}倍',ha='center',fontweight='bold',color='#20344b')
ax.axhline(1,color='#64748b',linestyle='--',linewidth=1.3,label='配对单卡基准 = 1.00')
ax.set_xticks(positions,directions);ax.set_ylim(0,1.18);ax.set_ylabel('相对单卡带宽（倍）')
ax.grid(axis='y',color='#d9e3ed',linewidth=.8,zorder=0);ax.legend(loc='upper right',frameon=True,facecolor='#f5f8fc',edgecolor='none',framealpha=1,fontsize=10)
fig.suptitle('实测结果：归一化展示',x=.105,ha='left',fontsize=20,fontweight='bold',color='#19374c')
ax.set_title('逐设备计算“并发带宽 ÷ 配对单卡带宽”，再取中位数',loc='left',fontsize=12,color='#52677e',pad=20)
fig.text(.105,.08,'同一受控测试快照，数值保留两位小数；不展示机器身份、设备规模或拓扑。',fontsize=10,color='#52677e')
fig.text(.105,.045,'H2D+D2H 的分子与分母均为双向合计速率；此图不表示硬件带宽上限。',fontsize=9.5,color='#52677e')
fig.subplots_adjust(top=.79,bottom=.20,left=.105,right=.96)
fig.savefig(out/'normalized-results.png',dpi=180,metadata={'Software':'matplotlib','Description':'实测归一化聚合结果，不含实际拓扑'})
fig.savefig(out/'normalized-results.svg',metadata={'Date':None,'Creator':'matplotlib','Title':'实测结果：归一化展示','Description':'舍入后的逐设备并发与配对单卡带宽比值中位数，不含硬件拓扑'})
svg_path=out/'normalized-results.svg'
svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
plt.close(fig)
