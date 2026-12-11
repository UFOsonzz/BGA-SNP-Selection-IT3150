"""Publication diagrams for the selection pipeline, nested CV and greedy loop."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/overview'

def diagram(name,boxes,edges,size=(12,6)):
    fig,ax=plt.subplots(figsize=size);ax.set(xlim=(0,12),ylim=(0,6));ax.axis('off')
    for x,y,w,h,text,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08,rounding_size=.12',fc=color,ec='#CCD5DC',lw=1.3))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11,color='#142832',linespacing=1.45)
    for start,end in edges:ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=18,color='#657986',lw=1.5))
    fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(OUT/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    diagram('pipeline',[(.2,4.2,2.5,1.2,'Snapshot genotype\nKidd-55 / Seldin-127','#EAF0F4'),(3.3,4.2,2.5,1.2,'QC trên train\nMI, AF, redundancy','#E6F3F4'),(6.4,4.2,2.5,1.2,'Shortlist các cặp\n128 / 256 / 1024','#E6F3F4'),(9.5,4.2,2.3,1.2,'Wrapper\nInner CV × 3','#F9EDEF'),(7.8,1.8,3.7,1.2,'Chốt SNP và K\nΔ inner ≤ 1 hoặc 0,5 pp','#F9EDEF'),(3.7,1.8,3.4,1.2,'Refit development\nDự đoán outer test','#EAF0F4'),(.3,1.8,2.6,1.2,'OOF theo seed\nBenchmark, SNP, gain','#E6F3F4')],
        [((2.8,4.8),(3.2,4.8)),((5.9,4.8),(6.3,4.8)),((9,4.8),(9.4,4.8)),((10.6,4.1),(10.6,3.1)),((7.7,2.4),(7.2,2.4)),((3.6,2.4),(3,2.4))])
    diagram('nested_cv',[(.3,4.5,11.4,.85,'2.504 cá thể · cùng split cho các cấu hình so sánh','#EAF0F4'),(.3,2.8,3,.95,'Outer test\n500–501 cá thể','#F9EDEF'),(3.9,2.8,7.8,.95,'Development: 2.003–2.004 cá thể\nQC, chọn SNP và K trong 3 inner folds','#E6F3F4'),(4,1,3.5,.95,'Inner train\nFit thống kê và classifier','#E6F3F4'),(8.1,1,3.5,.95,'Inner validation\nChấm panel ứng viên','#EAF0F4'),(.3,1,3,.95,'Đánh giá sau khi\nchốt panel và refit','#F9EDEF')],
        [((1.8,4.4),(1.8,3.9)),((7.8,4.4),(7.8,3.9)),((5.6,2.7),(5.6,2.1)),((9.8,2.7),(9.8,2.1)),((1.8,2.7),(1.8,2.1))])
    diagram('greedy_loop',[(.3,4.3,2.6,1,'Khởi tạo S = ∅\nChấm XGBoost full','#EAF0F4'),(3.6,4.3,3.8,1,'Xếp hạng cặp còn lại\nJ − R hoặc J + G + C_AF − R','#E6F3F4'),(8.1,4.3,3.6,1,'Giữ L cặp → thêm thử\nChấm accuracy inner','#E6F3F4'),(8.1,1.9,3.6,1,'Thêm cặp tốt nhất\nK tăng 2','#E6F3F4'),(3.6,1.9,3.8,1,'Kiểm tra Δ inner ≤ δ\nChưa đạt: lặp với S mới','#F9EDEF'),(.3,1.9,2.6,1,'Đạt ngưỡng\nLưu panel và K','#EAF0F4')],
        [((3,4.8),(3.5,4.8)),((7.5,4.8),(8,4.8)),((9.9,4.2),(9.9,3)),((8,2.4),(7.5,2.4)),((3.5,2.4),(3,2.4)),((5.5,3),(5.5,4.2))])
    print('3 diagrams generated')
if __name__=='__main__':main()
