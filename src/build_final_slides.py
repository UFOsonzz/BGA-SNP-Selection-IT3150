"""Whole-project presentation and a paired-statistics presentation for report 8."""
from pathlib import Path
import json,shutil
import pandas as pd
import numpy as np
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'slides';FIG=ROOT/'figures/overview'
RED='B71936';INK='192D3B';GRAY='5A6C77';TEAL='137D8D';LIGHT='F2F5F7'
DS={'kidd':'Kidd-55','seldin':'Seldin-127'};VN={'old':'Cũ','new':'Mới','xgboost_full':'XGBoost full','tabpfn_full':'TabPFN full'}
P=Presentation();P.slide_width=Inches(13.333);P.slide_height=Inches(7.5)

def box(s,x,y,w,h,fill,line=None):
    q=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));q.fill.solid();q.fill.fore_color.rgb=RGBColor.from_string(fill)
    if line:q.line.color.rgb=RGBColor.from_string(line)
    else:q.line.fill.background()
    return q

def text(s,x,y,w,h,value,size=22,color=INK,bold=False):
    q=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=q.text_frame;tf.word_wrap=True
    tf.margin_left=tf.margin_right=0;tf.margin_top=tf.margin_bottom=0
    for i,line in enumerate(str(value).split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.space_after=Pt(9)
        for r in p.runs:r.font.name='Lato';r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=RGBColor.from_string(color)
    return q

def slide(title,insight='',source=''):
    s=P.slides.add_slide(P.slide_layouts[6]);box(s,0,0,13.333,.13,RED)
    text(s,.5,.36,12.3,.65,title,29 if len(title)<64 else 26,INK,True)
    if insight:text(s,.52,1.15,12.2,.8,insight,21,TEAL,True)
    box(s,.5,6.94,12.3,.012,'D6DEE4');text(s,.52,7.06,11.7,.23,'IT3150 · Trần Lê Ngọc Tâm · '+source,10,GRAY)
    text(s,12.25,7.03,.6,.28,str(len(P.slides)),11,RED,True)
    s.notes_slide.notes_text_frame.text=source
    return s

def table(s,headers,rows,y=2.05,h=4.35,widths=None,size=18):
    q=s.shapes.add_table(len(rows)+1,len(headers),Inches(.52),Inches(y),Inches(12.27),Inches(h));t=q.table
    if widths:
        for c,w in zip(t.columns,widths):c.width=Inches(w)
    for i,row in enumerate([headers]+rows):
        for j,v in enumerate(row):
            c=t.cell(i,j);c.text=str(v);c.margin_left=c.margin_right=Inches(.1);c.margin_top=c.margin_bottom=Inches(.04);c.vertical_anchor=MSO_ANCHOR.MIDDLE
            c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string(RED if i==0 else ('F0F5F7' if i%2 else 'FFFFFF'))
            for p in c.text_frame.paragraphs:
                p.space_after=Pt(0)
                for r in p.runs:r.font.name='Lato';r.font.size=Pt(size);r.font.color.rgb=RGBColor.from_string('FFFFFF' if i==0 else INK);r.font.bold=i==0
    return t

def picture(s,path,y=1.98,h=4.7,x=.55,w=12.2):
    with Image.open(path) as im:iw,ih=im.size
    scale=min(w/iw,h/ih);ww=iw*scale;hh=ih*scale
    s.shapes.add_picture(str(path),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),Inches(ww),Inches(hh))

def cards(s,items):
    n=len(items);width=(12.25-.35*(n-1))/n
    for i,(head,body) in enumerate(items):
        x=.53+i*(width+.35);box(s,x,2.12,width,4.28,LIGHT)
        text(s,x+.22,2.4,width-.44,.8,head,24,RED,True)
        text(s,x+.22,3.4,width-.44,2.7,body,22)

def flow(s,name):
    from pptx.enum.shapes import MSO_CONNECTOR
    def node(x,y,w,h,label):
        box(s,x,y,w,h,LIGHT,'D4DEE4');text(s,x+.1,y+.18,w-.2,h-.24,label,18,INK,True)
    def arrow(x1,y1,x2,y2):
        q=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2));q.line.color.rgb=RGBColor.from_string(GRAY);q.line.width=Pt(1.6)
        from pptx.oxml.xmlchemy import OxmlElement
        end=OxmlElement('a:tailEnd');end.set('type','triangle');q.line._get_or_add_ln().append(end)
    if name=='pipeline':
        for x,label in [(.55,'Snapshot genotype\nKidd / Seldin'),(3.75,'Thống kê trên train\nMI, AF, redundancy'),(6.95,'Shortlist cặp\n128 / 256 / 1024'),(10.15,'Wrapper\nInner CV × 3')]:node(x,2.3,2.65,1.2,label)
        for x1,x2 in [(3.2,3.75),(6.4,6.95),(9.6,10.15)]:arrow(x1,2.9,x2,2.9)
        node(9,4.6,3.8,1.2,'Chốt SNP và K\nΔ inner ≤ δ');node(4.8,4.6,3.5,1.2,'Refit development\nDự đoán outer test');node(.55,4.6,3.5,1.2,'OOF theo seed\nBenchmark và gain')
        arrow(11.45,3.5,11.45,4.6);arrow(9,5.2,8.3,5.2);arrow(4.8,5.2,4.05,5.2)
    elif name=='greedy_loop':
        for x,label in [(.55,'S = ∅\nChấm full inner'),(4.75,'Xếp hạng cặp còn lại\nJ, G, C_AF và R'),(9,'Giữ L cặp\nChấm inner accuracy')]:node(x,2.3,3.8,1.2,label)
        node(9,4.6,3.8,1.2,'Thêm cặp tốt nhất\nK tăng 2');node(4.75,4.6,3.8,1.2,'Kiểm tra Δ inner ≤ δ\nChưa đạt: lặp');node(.55,4.6,3.8,1.2,'Đạt ngưỡng\nLưu panel và K')
        arrow(4.35,2.9,4.75,2.9);arrow(8.55,2.9,9,2.9);arrow(10.9,3.5,10.9,4.6);arrow(9,5.2,8.55,5.2);arrow(4.75,5.2,4.35,5.2);arrow(6.65,4.6,6.65,3.5)
    else:
        node(.55,2.1,12.25,.8,'2.504 cá thể · cùng split cho các cấu hình so sánh')
        node(.55,3.5,3.6,1.1,'Outer test\n500–501 cá thể');node(4.8,3.5,8,1.1,'Development: 2.003–2.004 cá thể\nQC, chọn SNP và K trong 3 inner folds')
        node(.55,5.25,3.6,1.1,'Đánh giá sau khi\nchốt panel và refit');node(4.8,5.25,3.6,1.1,'Inner train\nFit thống kê, classifier');node(9.2,5.25,3.6,1.1,'Inner validation\nChấm panel ứng viên')
        arrow(2.35,2.9,2.35,3.5);arrow(8.8,2.9,8.8,3.5);arrow(2.35,4.6,2.35,5.25);arrow(6.6,4.6,6.6,5.25);arrow(11,4.6,11,5.25)


def charts():
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
    meta=pd.read_csv(ROOT/'data/processed/samples.csv');counts=meta.superpopulation.value_counts().reindex(['AFR','AMR','EAS','EUR','SAS'])
    fig,ax=plt.subplots(figsize=(10,3.4));bars=ax.bar(counts.index,counts.values,color=['#B71936','#137D8D','#35566C','#698794','#91A7B0'])
    for bar,n in zip(bars,counts.values):ax.text(bar.get_x()+bar.get_width()/2,n+8,str(n),ha='center')
    ax.set(ylabel='Số cá thể',ylim=(0,760));ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(FIG/'cohort.png',dpi=180);plt.close(fig)
    d=pd.read_csv(ROOT/'results/week3/analysis/classification_metrics_oof_by_seed.csv')
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.5))
    for ax,ds in zip(axes,DS):
        q=d[(d.dataset==ds)&(d.k==20)].groupby(['model','method']).accuracy.mean()
        methods=['top_mi','mrmr','greedy_single','greedy_pair'];xx=np.arange(4)
        for model,off,col in [('xgboost',-.18,'#B71936'),('tabpfn',.18,'#137D8D')]:
            vals=[100*q.loc[(model,m)] for m in methods];bars=ax.bar(xx+off,vals,width=.34,color=col,label=model)
            for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.15,f'{v:.2f}',ha='center',fontsize=8)
        ax.set(title=DS[ds],ylim=(85,99),ylabel='Accuracy OOF (%)',xticks=xx,xticklabels=['Top MI','mRMR','Greedy đơn','Greedy cặp']);ax.legend(fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(FIG/'methods_k20.png',dpi=180);plt.close(fig)
    cl=pd.read_csv(ROOT/'results/week7/analysis/delta005_class_summary.csv');fig,axes=plt.subplots(1,2,figsize=(12.5,4.4))
    for ax,ds in zip(axes,DS):
        for v,col in [('old','#B71936'),('new','#137D8D')]:
            q=cl[(cl.dataset==ds)&(cl.variant==v)].set_index('ancestry').loc[['AFR','AMR','EAS','EUR','SAS']]
            ax.plot(q.index,100*q.f1_mean,'o-',label=VN[v],color=col)
        ax.set(title=DS[ds],ylabel='F1 từng lớp (%)',ylim=(65,101));ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(FIG/'class_f1_005.png',dpi=180);plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True);charts()
    full=pd.read_csv(ROOT/'results/week6/revision/metrics_extended_summary.csv')
    th=pd.read_csv(ROOT/'results/week7/analysis/reported_threshold_summary.csv')
    ext=pd.read_csv(ROOT/'results/week7/analysis/delta005_extended_summary.csv')
    seeds=pd.read_csv(ROOT/'results/week7/analysis/delta005_extended_by_seed.csv')
    s=slide('Pairwise SNP selection for biogeographical ancestry analysis.','Project 1 · IT3150')
    text(s,.65,2.35,11.8,1.35,'Panel gọn hơn, kết quả được kiểm tra\nqua nhiều phép chia dữ liệu',36,RED,True)
    text(s,.68,4.22,11.7,1.4,'Sinh viên: Trần Lê Ngọc Tâm · 202416346\nGiảng viên hướng dẫn: TS. Nguyễn Thị Thu Giang\nĐại học Bách khoa Hà Nội · 12/2026',23)
    s=slide('Bài toán: giữ ít SNP và giữ sức phân biệt','Dự đoán AFR, AMR, EAS, EUR và SAS từ genotype của từng cá thể.')
    cards(s,[('Đầu vào','Ma trận dosage SNP\nNhãn ancestry cho train\nDanh sách marker và rsID'),('Cần chọn','Một tập SNP S\nK = số SNP trong S\nĐánh đổi K với accuracy và F1'),('Cần đo','Dự đoán ngoài mẫu\nKhoảng cách tới full\nĐộ ổn định và chi phí')])
    s=slide('Những câu hỏi dẫn dắt thực nghiệm','Mỗi so sánh giữ rõ ngân sách SNP, classifier và phép chia mẫu.')
    text(s,.65,2.07,12,4.6,'1. Ở cùng K, xét cặp có lợi hơn chọn từng SNP?\n2. Tăng shortlist có cải thiện chất lượng đủ bù chi phí?\n3. G và độ phủ AF giúp chọn panel tốt hơn đến đâu?\n4. Hạ ngưỡng dừng đổi số SNP và chất lượng ra sao?\n5. Những marker và bước thêm nào gắn với phần tăng accuracy?',25)
    s=slide('Dữ liệu và phạm vi đánh giá','2.504 cá thể · 26 population · 5 superpopulation · hai tập marker.', 'data/processed/samples.csv; source snapshot cd84b3e2')
    picture(s,FIG/'cohort.png',y=2.05,h=3.3,w=8.1,x=.55)
    text(s,9,2.3,3.6,3.6,'Kidd: 55 SNP\nSeldin: 127 SNP khả dụng\nThiếu rs10954737 trong panel danh nghĩa 128\nCùng cohort và nhãn',22)
    s=slide('Các hướng tiếp cận liên quan','Filter nhanh; wrapper dùng chất lượng classifier để quyết định.', 'Cai et al. 2024; Heinzel et al. 2025; Hollmann et al. 2025')
    table(s,['Hướng','Ý tưởng','Điểm cần kiểm tra'],[['Top MI','Xếp hạng thông tin từng SNP','Marker mạnh có thể trùng tín hiệu'],['mRMR','Liên quan nhãn − dư thừa','Phụ thuộc cách đo redundancy'],['Greedy đơn','Thử thêm một SNP bằng classifier','Dễ bỏ lỡ cặp bổ sung nhau'],['Greedy cặp','Thử thêm hai SNP mỗi bước','Số cặp và số fit tăng nhanh'],['Shortlist + wrapper','Sàng lọc trước, chấm classifier sau','Ngân sách và chất lượng shortlist']],size=18,widths=[2.05,4.45,5.77])
    s=slide('Hai classifier, hai cơ chế dự đoán','XGBoost là mô hình chọn panel ở cấu hình thích nghi; TabPFN full là mốc tham chiếu.')
    cards(s,[('XGBoost','Dosage → ensemble cây\n80 cây, depth 3, lr 0,08\nFit lại ở mỗi subset\nChấm mean inner accuracy'),('TabPFN v2','Train + nhãn làm ngữ cảnh\nTransformer huấn luyện trước\nMột estimator, low-memory\nPanel tìm riêng ở đối chứng K cố định')])
    s=slide('Trực giác: hai marker có thể bổ sung nhau','Một SNP phân biệt tốt một tương phản; SNP khác giúp tách các nhóm còn lẫn.')
    cards(s,[('A và B','Cùng phản ánh một khác biệt ancestry\nTín hiệu thêm của B có thể nhỏ'),('A và C','C phân biệt nhóm A xử lý chưa tốt\nCặp có thể hữu ích hơn hai SNP mạnh riêng lẻ'),('Cách kiểm tra','Joint MI đề cử ứng viên\nInner CV đo chất lượng thật của panel')])
    for title,file,insight in [('Kiến trúc quy trình lựa chọn SNP','pipeline','Sàng lọc thống kê giảm không gian; wrapper quyết định cặp được thêm.'),('Greedy theo cặp và điều kiện dừng','greedy_loop','K tăng hai đơn vị mỗi bước; dừng bằng delta accuracy trên inner CV.')]:
        s=slide(title,insight);flow(s,file)
    s=slide('Điểm sàng lọc: thông tin cặp và tín hiệu dư thừa','Các thành phần đều được tính trên inner train.')
    text(s,.65,2.1,12,1.45,'J(a,b) = I((Xa, Xb); Y)\nG(a,b) = J(a,b) − max{I(Xa;Y), I(Xb;Y)}',27,INK,True)
    text(s,.65,3.85,12,2.35,'J đo thông tin của tổ hợp hai genotype về nhãn.\nG đo phần tăng so với SNP đơn mạnh hơn.\nR đo MI trung bình của hai SNP ứng viên với panel đã chọn.\nJoint genotype dùng tối đa 9 trạng thái; classifier vẫn nhận hai cột SNP.',23)
    s=slide('Độ phủ AF và hai công thức shortlist','Ưu tiên tín hiệu phân biệt những cặp ancestry panel đang thiếu.')
    text(s,.65,2.05,12,1.6,'D(T) = mean qua 10 cặp ancestry của max (AFj,u − AFj,v)²\nC_AF = D(S+a+b) − max{D(S+a), D(S+b)}',24,INK,True)
    text(s,.65,4.05,12,1.7,'Cũ: Q = J − R\nMới: Q = minmax(J) + minmax(G) + minmax(C_AF) − minmax(R)',25,RED,True)
    text(s,.65,6.05,12,.55,'Min-max theo các cặp khả dụng trong từng inner train; thành phần hằng được đặt bằng 0.',18,GRAY)
    s=slide('Nested CV: tách lựa chọn và đánh giá','5 outer folds × 3 inner folds; ghép đúng OOF trước khi tính metric theo seed.')
    flow(s,'nested_cv')
    s=slide('Kịch bản thực nghiệm và đối chứng','3 seed ở so sánh phương pháp ban đầu; 5 seed ở các so sánh shortlist và ngưỡng.')
    table(s,['Kịch bản','Thay đổi chính','Điều kiện so'],[['Thăm dò','Một split, số cây và cỡ mẫu','Ghi rõ cấu hình riêng'],['So phương pháp','Top MI / mRMR / đơn / cặp','Cùng K, classifier, split'],['Ngân sách shortlist','128 → 256 → 1024','Đọc cả accuracy, F1, số fit'],['Công thức','J − R và J + G + C_AF − R','XGBoost, L=1024, cùng split'],['Ngưỡng dừng','1 pp và 0,5 pp','Cùng đường chọn và dự đoán outer'],['Diễn giải','AF, tần suất, ablation, gain','Phân tích sau bước chọn panel']],size=17,widths=[2.6,5.2,4.47])
    s=slide('Đọc accuracy, precision, recall và F1','Các bảng dùng %; chênh lệch dùng điểm phần trăm (pp).')
    cards(s,[('Accuracy','Số dự đoán đúng / N\nChấm wrapper bằng accuracy inner\nĐánh giá bằng accuracy OOF'),('Precision và recall','Pc = TPc / (TPc + FPc)\nRc = TPc / (TPc + FNc)\nTheo dõi từng ancestry'),('Macro-F1','F1c = 2PcRc / (Pc + Rc)\nLấy trung bình F1 qua 5 lớp\nSD mô tả biến thiên qua seed')])
    s=slide('Mốc full: chất lượng với toàn bộ SNP','Trung bình ± SD của 5 seed; mỗi seed có 2.504 dự đoán OOF.', 'results/week6/revision/metrics_extended_summary.csv')
    rows=[]
    for r in full[full.variant.str.contains('full')].itertuples():rows.append([DS[r.dataset],VN[r.variant],int(r.k_mean_mean),f'{100*r.accuracy_mean:.3f} ± {100*r.accuracy_std:.3f}',f'{100*r.macro_f1_mean:.3f}',f'{100*r.macro_recall_mean:.3f}'])
    table(s,['Panel','Classifier','K','Accuracy (%)','Macro-F1','Macro-R'],rows,size=20,h=3.8)
    s=slide('Thăm dò: validation cần được kiểm tra ngoài mẫu','K chọn trên validation có thể cho mức giảm lớn hơn khi chuyển sang test.', 'results/quick/test_metrics_published.csv')
    q=pd.read_csv(ROOT/'results/quick/test_metrics_published.csv');rows=[]
    for ds,k in [('kidd',8),('seldin',6)]:
        r=q[(q.dataset==ds)&(q.method=='greedy_pair')&(q.k==k)].iloc[0];f=q[(q.dataset==ds)&(q.method=='greedy_pair')&(q.k=={'kidd':55,'seldin':127}[ds])].iloc[0]
        rows.append([DS[ds],1200,40,k,f'{100*r.accuracy:.2f}',f'{100*r.macro_f1:.2f}',f'{100*f.accuracy:.2f}'])
    table(s,['Panel','Cá thể','Cây','K','Acc test','F1 test','Acc full test'],rows,h=2.25,size=20)
    text(s,.65,4.75,12,1.35,'Các kết quả thăm dò dẫn đến thiết kế nested CV.\nBenchmark của các giai đoạn được đọc trong đúng cohort, số cây và phép chia tương ứng.',24)
    s=slide('Ở cùng K=20, hiệu quả phụ thuộc classifier','Top MI, mRMR, greedy đơn và greedy cặp được so trên cùng split.', 'results/week3/analysis/classification_metrics_oof_by_seed.csv; 3 seed')
    picture(s,FIG/'methods_k20.png')
    s=slide('Shortlist 128 và 256 ở cùng K=20','XGBoost hưởng lợi rõ hơn từ tăng ngân sách trong phép so này.', 'results/week4/analysis/summary_K20.csv; 5 seed')
    q=pd.read_csv(ROOT/'results/week4/analysis/summary_K20.csv');rows=[]
    for r in q.itertuples():rows.append([DS[r.dataset],r.model,int(r.budget),f'{100*r.accuracy_mean:.3f} ± {100*r.accuracy_std:.3f}',f'{100*r.macro_f1_mean:.3f}'])
    table(s,['Panel','Classifier','L','Accuracy (%)','Macro-F1 (%)'],rows,size=18,h=4.5)
    s=slide('Shortlist lớn hơn ở cùng số SNP','Cố định K để tách ảnh hưởng ngân sách ứng viên khỏi kích thước panel.', 'results/week6/revision/shortlist_fixed_K_by_seed.csv; 5 seed')
    q=pd.read_csv(ROOT/'results/week6/revision/shortlist_fixed_K_by_seed.csv').groupby(['dataset','k','budget','formula']).agg(acc=('accuracy','mean'),f1=('macro_f1','mean')).reset_index()
    rows=[[DS[r.dataset],int(r.k),int(r.budget),VN[r.formula],f'{100*r.acc:.3f}',f'{100*r.f1:.3f}'] for r in q.itertuples()]
    table(s,['Panel','K','L','Công thức','Accuracy','Macro-F1'],rows,size=17,h=4.55)
    s=slide('Chất lượng cần được cân nhắc cùng chi phí','Shortlist và cache kiểm soát số subset phải chấm trong inner CV.', 'results/week6/analysis/compute_cost.csv')
    q=pd.read_csv(ROOT/'results/week6/analysis/compute_cost.csv');rows=[]
    for ds,g in q.groupby('dataset'):rows.append([DS[ds],f'{int(g.scores_imported.sum()):,}',f'{int(g.scores_new.sum()):,}',f'{int(g.new_inner_fits.sum()):,}'])
    table(s,['Panel','Subset nhập cache','Subset chấm mới','Lượt fit inner mới'],rows,h=2.4,size=21)
    text(s,.65,5,12,1.25,'Mỗi subset mới dùng 3 lượt fit inner.\nSố liệu đếm phần tìm kiếm; cache có thể được dùng chung giữa hai công thức.',23)
    for ds in DS:
        s=slide('Chọn K thích nghi · '+DS[ds],'Delta so XGBoost full trên inner; accuracy và F1 đo trên outer OOF.', 'results/week7/analysis/reported_threshold_summary.csv')
        rows=[]
        for r in th[th.dataset==ds].itertuples():rows.append([VN[r.variant],f'{r.margin_pp:g}',f'{r.k_mean_mean:.2f}',f'{100*r.accuracy_mean:.3f} ± {100*r.accuracy_std:.3f}',f'{100*r.macro_f1_mean:.3f}'])
        for r in full[(full.dataset==ds)&full.variant.str.contains('full')].itertuples():rows.append([VN[r.variant],'—',f'{r.k_mean_mean:.0f}',f'{100*r.accuracy_mean:.3f} ± {100*r.accuracy_std:.3f}',f'{100*r.macro_f1_mean:.3f}'])
        table(s,['Cấu hình','δ inner (pp)','K mean','Accuracy (%)','Macro-F1 (%)'],rows,h=4.3,size=19)
    s=slide('Mức nén và chất lượng của panel 0,5 pp','Giảm khoảng 2/3 số marker; khoảng cách chất lượng tới full vẫn cần theo dõi.', 'results/week7/analysis/delta005_panel_summary.csv')
    picture(s,ROOT/'figures/week7/threshold_full_comparison.png')
    for ds in DS:
        s=slide('Độ ổn định qua seed · '+DS[ds],'Ngưỡng inner 0,5 pp; mỗi ô chất lượng là accuracy / macro-F1 (%).', 'results/week7/analysis/delta005_extended_by_seed.csv')
        rows=[]
        for seed in [42,2024,2026,7,12345]:
            q=seeds[(seeds.dataset==ds)&(seeds.seed==seed)].set_index('variant')
            rows.append([seed,f'{q.loc["new","k_mean"]:.1f}']+[f'{100*q.loc[v,"accuracy"]:.3f} / {100*q.loc[v,"macro_f1"]:.3f}' for v in ['old','new','xgboost_full','tabpfn_full']])
        table(s,['Seed','K mới TB','Cũ Acc/F1','Mới Acc/F1','XGB full','TabPFN full'],rows,size=17,h=4.3)
    s=slide('Chất lượng theo từng ancestry','Macro-F1 theo dõi cả các nhóm có ít cá thể hơn.', 'results/week7/analysis/delta005_class_summary.csv; ngưỡng 0,5 pp')
    picture(s,FIG/'class_f1_005.png')
    s=slide('Tần số allele giúp đọc tín hiệu của marker','AF toàn cohort phục vụ diễn giải; bước shortlist chỉ dùng AF inner train.', 'figures/week6/revision/marker_AF.png; ngưỡng 1 pp')
    picture(s,ROOT/'figures/week6/revision/marker_AF.png')
    s=slide('Một panel cụ thể: 14 SNP Kidd','Seed 42/fold 0 ở ngưỡng 1 pp; K trung bình toàn cấu hình là 13,52.', 'results/week7/preflight/example_kidd_seed42_fold0_K14.csv')
    q=pd.read_csv(ROOT/'results/week7/preflight/example_kidd_seed42_fold0_K14.csv').sort_values('inner_train_mi_nats',ascending=False)
    rows=[[r.rsid,f'{r.inner_train_mi_nats:.3f}',f'{r.allele_frequency_range:.3f}',f'{100*r.selection_frequency:.0f}%'] for r in q.itertuples()]
    table(s,['rsID','MI train (nat)','AF max−min','Tần suất chọn /25'],rows,size=14,h=4.65)
    s=slide('Đóng góp có điều kiện khi bỏ từng SNP','Panel 1 pp: bỏ một SNP, fit lại và đo mức giảm trên outer test.', 'results/week7/analysis/snp_ablation_summary.csv')
    picture(s,ROOT/'figures/week7/snp_ablation.png')
    s=slide('Những SNP nào góp phần vào mức tăng accuracy?','Kidd: rs12913832 · Seldin: rs4984913, rs12130799 và rs12544346.', 'results/week8/threshold_gain_summary.csv')
    q=pd.read_csv(ROOT/'results/week8/threshold_gain_summary.csv');rows=[]
    for r in q.itertuples():rows.append([DS[r.dataset]+'/'+VN[r.variant],f'{r.added_mean:.2f}',int(r.corrected_total),int(r.broken_total),int(r.net_correct_total),f'{r.accuracy_gain_pp:+.3f}'])
    table(s,['Panel/công thức','SNP thêm TB','Sai→đúng','Đúng→sai','Tăng ròng','Δ Acc (pp)'],rows,size=18,h=3.55)
    text(s,.65,5.95,12,.65,'Cộng qua 5 lần OOF trên cùng 2.504 cá thể. Xếp SNP theo tổng tăng ròng ở những bước chứa SNP đó.',19,GRAY)
    ranked=pd.read_csv(ROOT/'results/week8/snp_gain_ranking.csv')
    for ds,title,insight,foot in [
        ('kidd','Kidd: rs12913832 có mức tăng nổi bật nhất','Hai bước chứa rs12913832 tăng ròng 18 lượt đúng, chiếm 36,7% mức tăng chung.',
         'rs12913832 + rs4918664: +12 lượt; rs12913832 + rs3823159: +6 lượt. Số liệu giữa các hàng SNP có phần giao nhau.'),
        ('seldin','Seldin: ba SNP gắn với hơn nửa mức tăng','Các bước chứa rs4984913, rs12130799 hoặc rs12544346 tăng ròng 38 lượt, chiếm 52,8%.',
         'Nhóm ba SNP được tính mỗi bước một lần. rs1760921 xuất hiện 7 lần nhưng các bước chứa nó giảm ròng 3 lượt.')]:
        s=slide(title,insight,'results/week8/snp_gain_ranking.csv; highlighted_snp_groups.csv')
        rows=[[r.rsid,int(r.n_steps),f'{r.positive_steps}/{r.zero_steps}/{r.negative_steps}',int(r.net_correct_in_steps),f'{r.associated_oof_gain_pp:+.3f}'] for r in ranked[(ranked.dataset==ds)&(ranked.variant=='new')].head(6).itertuples()]
        table(s,['SNP','Số bước','Tăng/hòa/giảm','Đúng tăng ròng','Quy đổi OOF (pp)'],rows,size=19,y=2.15,h=3.55,widths=[2.5,1.4,2.25,2.7,3.42])
        text(s,.65,5.95,12,.7,foot,18,GRAY)
    s=slide('Mức tăng ở các bước chứa từng SNP','Xếp theo sai→đúng trừ đúng→sai; mỗi bước gồm hai SNP và fit lại classifier.', 'results/week8/snp_gain_ranking.csv')
    picture(s,ROOT/'figures/week8/snp_gain_ranking.png')
    s=slide('Những cặp SNP tạo mức tăng lớn nhất','Kidd: rs12913832 + rs4918664 · Seldin: rs12629908 + rs8035124.', 'results/week8/pair_contributions.csv')
    picture(s,ROOT/'figures/week8/pair_gain_decomposition.png',h=4.25)
    text(s,.65,6.35,12,.4,'Cặp dẫn đầu đóng góp lần lượt 24,5% và 12,5% mức tăng ròng. Tổng các cặp khớp với gain cuối cùng.',17,GRAY)
    s=slide('Những giới hạn cần giữ khi đọc kết quả','Mức nén rõ; ưu thế giữa hai công thức còn nhỏ và phụ thuộc cấu hình.')
    cards(s,[('Đánh giá nội bộ','Cùng cohort qua nhiều seed\nSD mô tả biến thiên split\nCần cohort độc lập'),('Đường tìm kiếm','Greedy nhạy với lựa chọn sớm\nShortlist có thể bỏ sót cặp tốt\nOuter gap có thể lớn hơn δ inner'),('Diễn giải SNP','Tần suất gắn với đường chọn\nAblation phụ thuộc panel\nGain cặp chưa tách hiệu ứng SNP đơn')])
    s=slide('Kết luận: panel gọn và quy trình đánh giá rõ ràng','Đồ án tạo bước tiến rõ về mức nén, khả năng truy vết và phân tích marker.')
    cards(s,[('Kidd: 55 → 16 SNP','Giảm 70,9% marker\nAccuracy 94,832%\nMacro-F1 93,660%'),('Seldin: 127 → 41,44','Giảm 67,4% marker\nAccuracy 91,717%\nMacro-F1 90,177%'),('Kết quả thực hiện','Nested CV và benchmark nhiều seed\nSo phương pháp ở cùng K\nGiải thích SNP và phần tăng accuracy')])
    s=slide('Hướng phát triển và lời cảm ơn','Từ panel thực nghiệm đến đánh giá trên dữ liệu độc lập.')
    text(s,.65,2.1,12,2.5,'Cố định các panel có triển vọng và kiểm tra cohort ngoài.\nKhảo sát missing genotype và độ ổn định ở các bước cuối.\nĐánh giá riêng từng marker trong nhóm SNP bổ sung.',26)
    text(s,.65,5.15,12,1.3,'Em xin chân thành cảm ơn Cô Nguyễn Thị Thu Giang\nđã nhiệt tình hướng dẫn và hỗ trợ em trong suốt học phần.',25,RED,True)
    s=slide('Nguồn dữ liệu và các bảng đối chiếu','Dữ liệu thực nghiệm được cố định theo snapshot của project.')
    text(s,.65,2.12,12,3.7,'Dataset: Linh126-minari / Project1_HUST_2026 · commit cd84b3e2\nGenotype 192 AISNP; định nghĩa Kidd-55 và Seldin-128\n\nBenchmark: results/week3, week4, week6, week7\nPhân tích SNP bổ sung và gain: results/week8\nMã nguồn, cấu hình và CSV được nộp kèm đồ án.',24)
    dest=OUT/'SLIDE_Bao_cao_tong_hop.pptx';P.save(dest)
    forbidden=['đã sửa','đã chạy thêm','không phải','chứ không','bản cập nhật','1000 Genomes']
    alltext='\n'.join(sh.text for sl in P.slides for sh in sl.shapes if sh.has_text_frame)
    for phrase in forbidden:assert phrase.lower() not in alltext.lower(),phrase
    for sl in P.slides:
        for sh in sl.shapes:assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=P.slide_width+20000 and sh.top+sh.height<=P.slide_height+20000
    (OUT/'verification.json').write_text(json.dumps(dict(status='passed',slides=len(P.slides),organization='whole project',data_source='saved experimental CSV; no model fits'),ensure_ascii=False,indent=2)+'\n')
    print(dest,len(P.slides),'slides')
    build_week8()


def build_week8():
    """Replace the six report-8 slides while preserving the user's first 65."""
    from zipfile import ZipFile,ZIP_DEFLATED
    import re
    full=OUT/'BGA_HUST_Feature_Selection_Tuan1_den_Tuan8.pptx'
    with ZipFile(full) as archive:original={n:archive.read(n) for n in archive.namelist()}
    cumulative=Presentation(full)
    for i in range(len(cumulative.slides)-1,64,-1):
        element=cumulative.slides._sldIdLst[i];cumulative.part.drop_rel(element.rId);cumulative.slides._sldIdLst.remove(element)
    def page(title,subtitle,foot):
        s=cumulative.slides.add_slide(cumulative.slide_layouts[1])
        for sh in list(s.shapes):sh._element.getparent().remove(sh._element)
        text(s,.26,.08,9.48,.5,title,23,'FFFFFF',True)
        text(s,.47,1.08,9.06,.7,subtitle,19,RED,True)
        text(s,.47,6.22,9.06,.74,foot,12,GRAY)
        text(s,8.94,7.23,.73,.21,str(len(cumulative.slides)),12,RED,True)
        s.notes_slide.notes_text_frame.text='Nguồn: results/week8/snp_gain_ranking.csv, highlighted_snp_groups.csv và pair_contributions.csv. Các bước chứa SNP có phần giao nhau; gain của nhóm tính mỗi bước một lần.'
        return s
    def paragraphs(s,items):
        for i,(head,body) in enumerate(items):
            y=1.95+i*1.35;text(s,.47,y,9.06,.4,head,21,RED,True);text(s,.47,y+.45,9.06,.85,body,19)
    def grid(s,headers,rows,widths,size=16):
        q=s.shapes.add_table(len(rows)+1,len(headers),Inches(.47),Inches(2),Inches(9.06),Inches(3.85));t=q.table
        for c,w in zip(t.columns,widths):c.width=Inches(w)
        for i,row in enumerate([headers]+rows):
            for j,value in enumerate(row):
                c=t.cell(i,j);c.text=str(value);c.vertical_anchor=MSO_ANCHOR.MIDDLE
                c.margin_left=c.margin_right=Inches(.07);c.margin_top=c.margin_bottom=Inches(.04)
                c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string(RED if i==0 else ('F8F3F4' if i%2 else 'FFFFFF'))
                for p in c.text_frame.paragraphs:
                    p.space_after=Pt(0)
                    for r in p.runs:r.font.name='Lato';r.font.size=Pt(size);r.font.bold=i==0;r.font.color.rgb=RGBColor.from_string('FFFFFF' if i==0 else INK)
    s=page('Tuần 8 · SNP nào góp phần tăng accuracy?','Hạ ngưỡng inner từ 1 xuống 0,5 pp · công thức mới','Ghép panel và dự đoán theo cùng seed/fold. Mỗi bộ marker có 25 cặp fold trên cùng cohort 2.504 cá thể; các seed dùng lại cohort.')
    paragraphs(s,[('Kidd · accuracy +0,391 pp','Hai bước chứa rs12913832 tăng ròng 18 lượt đúng, tương ứng 36,7% mức tăng chung.'),('Seldin · accuracy +0,575 pp','Các bước chứa rs4984913, rs12130799 hoặc rs12544346 tăng ròng 38 lượt, tương ứng 52,8%.'),('Cách xác định marker nổi bật','Xếp theo tổng sai→đúng trừ đúng→sai ở những bước chứa SNP; xét thêm số bước tăng, hòa và giảm.')])
    ranked=pd.read_csv(ROOT/'results/week8/snp_gain_ranking.csv')
    for ds,title,subtitle,foot in [
        ('kidd','Tuần 8 · Các SNP nổi bật trên Kidd','rs12913832 dẫn đầu với hai bước cùng tăng accuracy','rs12913832 đi cùng rs4918664 ở bước +12 lượt và rs3823159 ở bước +6 lượt. Hai SNP cùng cặp chia sẻ kết quả của bước; các hàng có phần giao nhau.'),
        ('seldin','Tuần 8 · Các SNP nổi bật trên Seldin','rs4984913, rs12130799 và rs12544346 có tổng tăng ròng cao nhất','Gộp ba SNP và tính mỗi bước một lần: +38 lượt, quy đổi +0,304 pp, chiếm 52,8% gain Seldin. rs4984913 có bốn bước tăng và một bước hòa.')]:
        s=page(title,subtitle,foot)
        rows=[[r.rsid,int(r.n_steps),f'{r.positive_steps}/{r.zero_steps}/{r.negative_steps}',int(r.net_correct_in_steps),f'{r.associated_oof_gain_pp:+.3f}'] for r in ranked[(ranked.dataset==ds)&(ranked.variant=='new')].head(6).itertuples()]
        grid(s,['SNP','Số bước','Tăng/hòa/giảm','Ròng','OOF (pp)'],rows,[2.40,1.15,2.25,1.40,1.86])
    s=page('Tuần 8 · Mức tăng ở các bước chứa SNP','Xếp theo tổng tăng ròng; nhãn ghi số bước tăng / số bước xuất hiện','Mức tăng gồm hai SNP được thêm và việc fit lại classifier trong panel cụ thể. Số liệu các SNP cùng cặp có phần giao nhau.')
    picture(s,ROOT/'figures/week8/snp_gain_ranking.png',x=.47,w=9.06,y=1.95,h=4.1)
    s=page('Tuần 8 · Những cặp SNP tạo mức tăng lớn','Các cặp dẫn đầu được đối chiếu bằng dự đoán ở từng bước','Đóng góp OOF = số lượt đúng tăng ròng / 12.520 × 100. Mỗi cặp trong bảng xuất hiện ở một fold; toàn bộ cặp cộng lại khớp mức tăng cuối cùng.')
    pairs=pd.read_csv(ROOT/'results/week8/pair_contributions.csv');rows=[]
    for ds in DS:
        for r in pairs[(pairs.dataset==ds)&(pairs.variant=='new')].head(3).itertuples():
            rows.append([DS[ds].split('-')[0],r.added_pair.replace(';',' + '),int(r.net_correct_sum),f'{r.contribution_to_mean_oof_pp:+.3f}'])
    grid(s,['Panel','Cặp SNP','Ròng','OOF (pp)'],rows,[1.1,4.85,1.25,1.86],15)
    s=page('Kết luận tuần 8 · Các marker nổi bật','Xác định được những SNP và cặp đi cùng mức tăng ngoài mẫu','Các rsID nổi bật là ứng viên cho đánh giá sâu hơn. Phép bỏ riêng từng SNP khỏi panel mở rộng sẽ giúp tách vai trò của marker khỏi SNP đi cùng.')
    paragraphs(s,[('Kidd','rs12913832 nổi bật; hai SNP đi cùng là rs4918664 và rs3823159. Riêng cặp rs12913832 + rs4918664 chiếm 24,5% mức tăng chung.'),('Seldin','rs4984913, rs12130799 và rs12544346 gắn với 52,8% mức tăng chung. Cặp rs12629908 + rs8035124 tạo bước tăng lớn nhất.'),('Thay đổi theo ancestry','AMR tăng recall 1,095 pp trên Kidd và 2,305 pp trên Seldin. Tổng mức tăng ròng tương ứng là 49 và 72 lượt qua năm lần OOF.')])
    cumulative.save(full)
    with ZipFile(full) as archive:updated={n:archive.read(n) for n in archive.namelist()}
    for name,data in original.items():
        m=re.fullmatch(r'ppt/slides/(?:_rels/)?slide(\d+)\.xml(?:\.rels)?',name)
        if (m and int(m.group(1))<=65) or name.startswith(('ppt/slideLayouts/','ppt/slideMasters/','ppt/theme/')):updated[name]=data
    with ZipFile(full,'w',ZIP_DEFLATED) as archive:
        for name,data in updated.items():archive.writestr(name,data)
    with ZipFile(full) as archive:
        for i in range(1,66):assert archive.read(f'ppt/slides/slide{i}.xml')==original[f'ppt/slides/slide{i}.xml']
    weekly=Presentation(full)
    for i in range(64,-1,-1):
        element=weekly.slides._sldIdLst[i];weekly.part.drop_rel(element.rId);weekly.slides._sldIdLst.remove(element)
    weekly.save(OUT/'Bao_cao_tuan_08.pptx')
    print('Report 8: six slides; preserved the first 65 cumulative slides.')

if __name__=='__main__':main()
