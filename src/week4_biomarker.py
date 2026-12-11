"""Post-hoc ancestry-marker interpretation; never feeds annotation into selection."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import combinations
import argparse
import json
import time
import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import week3_cv as core
from week4_experiment import SEEDS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/week4/biomarker';REPORT=ROOT/'reports/week4';FIG=ROOT/'figures/week4'


def fetch_vep(rsid):
    path=OUT/'ensembl_grch37'/f'{rsid}.json';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('http_status')==200:return old
    url=f'https://grch37.rest.ensembl.org/vep/human/id/{rsid}'
    result=dict(rsid=rsid,url=url,accessed_utc=datetime.now(timezone.utc).isoformat())
    for attempt in range(3):
        try:
            r=requests.get(url,params={'content-type':'application/json','canonical':1},timeout=30)
            if r.status_code==429:
                time.sleep(min(float(r.headers.get('Retry-After',2)),10));continue
            result.update(http_status=r.status_code,response=r.json())
            break
        except (requests.RequestException,ValueError) as e:
            result['error']=f'{type(e).__name__}: {e}'
            time.sleep(1)
    core.atomic(path,result)
    return result


def baseline_frequencies():
    rows=[]
    for ds in ['kidd','seldin']:
        for model in ['xgboost','tabpfn']:
            sets=[]
            for folder in (ROOT/'results/week3/raw').glob(f'{ds}_{model}_s*_f*'):
                frozen=json.loads((folder/'frozen_selection.json').read_text())
                sets.append(set(frozen['panels']['greedy_pair']['10']['rsids']))
            assert len(sets)==15
            for rs in sorted(set.union(*sets)):
                rows.append(dict(budget=128,dataset=ds,model=model,k=10,rsid=rs,frequency=sum(rs in a for a in sets)/15,n_panels=15))
    return pd.DataFrame(rows)


def run(provisional=False):
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    if provisional:
        freq=baseline_frequencies();label='thăm dò từ kết quả tuần 3, shortlist 128, 3 seed × 5 folds'
        seeds=[42,2024,2026]
    else:
        check=json.loads((ROOT/'results/week4/analysis/verification.json').read_text());assert check['status']=='passed'
        freq=pd.read_csv(ROOT/'results/week4/analysis/selection_frequency.csv')
        freq=freq[(freq.budget==256)&(freq.k==10)]
        label='tuần 4, shortlist 256, 5 seed × 5 folds';seeds=SEEDS
    meta=pd.read_csv(ROOT/'data/processed/samples.csv');y=LabelEncoder().fit_transform(meta.superpopulation)
    splits=core.make_manifest(meta,seeds)
    features=[];alleles=[];redundancies=[]
    for ds in ['kidd','seldin']:
        frame=pd.read_csv(ROOT/f'data/processed/{ds}_dosage.csv');markers=pd.read_csv(ROOT/f'data/processed/{ds}_markers.csv')
        assert frame['sample'].tolist()==meta['sample'].tolist()
        x=frame.iloc[:,1:].to_numpy(float)
        # All observed dosage cells are present in these public panels.
        assert not np.isnan(x).any()
        inner_mi=[]
        for row in splits:
            for part in row['inner']:
                tr=part['train']
                inner_mi.append([core.discrete_mi(x[tr,j],y[tr]) for j in range(x.shape[1])])
        mi=np.mean(inner_mi,axis=0)
        selection=freq[freq.dataset==ds].groupby('rsid').frequency.mean()
        af=np.vstack([x[(meta.superpopulation==name).to_numpy()].mean(axis=0)/2 for name in ['AFR','AMR','EAS','EUR','SAS']])
        weights=meta.superpopulation.value_counts(normalize=True).reindex(['AFR','AMR','EAS','EUR','SAS']).to_numpy()
        pbar=weights@af;ht=2*pbar*(1-pbar);hs=weights@(2*af*(1-af))
        differentiation=np.divide(ht-hs,ht,out=np.zeros_like(ht),where=ht>0)
        for j,rs in enumerate(frame.columns[1:]):
            m=markers[markers.rsid==rs].iloc[0]
            features.append(dict(dataset=ds,rsid=rs,chromosome=str(m.chromosome),position=int(m.position),ref=m.ref,alt=m.alt,
                selection_frequency_K10=selection.get(rs,0.),inner_train_mi_nats=mi[j],
                allele_frequency_range=af[:,j].max()-af[:,j].min(),heterozygosity_differentiation_index=differentiation[j]))
            for z,name in enumerate(['AFR','AMR','EAS','EUR','SAS']):
                alleles.append(dict(dataset=ds,rsid=rs,ancestry=name,alt=m.alt,alt_allele_frequency=af[z,j],n_individuals=int((meta.superpopulation==name).sum())))
        top=selection.sort_values(ascending=False).head(12).index.tolist()
        ids=[frame.columns[1:].tolist().index(rs) for rs in top]
        residual=x.copy()
        for name in meta.superpopulation.unique():
            mask=(meta.superpopulation==name).to_numpy();residual[mask]-=residual[mask].mean(axis=0)
        def r2(a,b):
            if np.std(a)==0 or np.std(b)==0:return np.nan
            return np.corrcoef(a,b)[0,1]**2
        for a,b in combinations(ids,2):
            redundancies.append(dict(dataset=ds,rsid_a=frame.columns[a+1],rsid_b=frame.columns[b+1],
                pooled_dosage_r2=r2(x[:,a],x[:,b]),ancestry_centered_dosage_r2=r2(residual[:,a],residual[:,b])))
    features=pd.DataFrame(features);alleles=pd.DataFrame(alleles)
    top=features.sort_values(['selection_frequency_K10','inner_train_mi_nats'],ascending=False).groupby('dataset').head(12)
    rsids=sorted(set(top.rsid)|{'rs1426654'})
    with ThreadPoolExecutor(max_workers=3) as pool:annotations=list(pool.map(fetch_vep,rsids))
    lookup={a['rsid']:a for a in annotations};ann=[]
    for row in features[features.rsid.isin(rsids)].itertuples():
        source=lookup[row.rsid]
        response=source.get('response',[])
        matches=[v for v in response if isinstance(v,dict) and v.get('assembly_name')=='GRCh37' and str(v.get('seq_region_name'))==row.chromosome and v.get('start')==row.position] if isinstance(response,list) else []
        v=matches[0] if matches else {}
        expected={row.ref,row.alt};observed=set(v.get('allele_string','').split('/'))
        genes=sorted({t['gene_symbol'] for t in v.get('transcript_consequences',[]) if t.get('gene_symbol')})
        ann.append(dict(dataset=row.dataset,rsid=row.rsid,http_status=source.get('http_status'),
            coordinate_match=bool(matches),alleles_match=bool(matches and expected<=observed),
            assembly=v.get('assembly_name',''),gene_symbols=';'.join(genes),most_severe_consequence=v.get('most_severe_consequence',''),
            source_url=source['url'],accessed_utc=source['accessed_utc']))
    ann=pd.DataFrame(ann)
    features=features.merge(ann,on=['dataset','rsid'],how='left',validate='one_to_one')
    features.to_csv(OUT/'marker_evidence.csv',index=False)
    alleles.to_csv(OUT/'allele_frequencies.csv',index=False)
    pd.DataFrame(redundancies).to_csv(OUT/'dosage_redundancy.csv',index=False)
    ann.to_csv(OUT/'annotation_audit.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.5),layout='constrained')
    for ax,ds in zip(axes,['kidd','seldin']):
        names=features[features.dataset==ds].nlargest(8,'selection_frequency_K10').rsid.tolist()
        values=alleles[alleles.dataset==ds].pivot(index='rsid',columns='ancestry',values='alt_allele_frequency').reindex(index=names,columns=['AFR','AMR','EAS','EUR','SAS'])
        im=ax.imshow(values,vmin=0,vmax=1,cmap='YlOrRd',aspect='auto')
        ax.set(xticks=range(5),xticklabels=values.columns,yticks=range(len(names)),yticklabels=names,title=ds.capitalize()+' / top stable K=10')
        for i in range(len(names)):
            for j in range(5):ax.text(j,i,f'{values.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if values.iloc[i,j]>.65 else 'black')
    fig.colorbar(im,ax=axes,label='ALT allele frequency (descriptive, all 2504 people)',shrink=.85)
    fig.savefig(FIG/'biomarker_allele_frequencies.png',dpi=200,bbox_inches='tight');fig.savefig(FIG/'biomarker_allele_frequencies.svg',bbox_inches='tight');plt.close(fig)
    lines=['# Ý tưởng và phân tích thăm dò biomarker / ancestry-informative marker','',f'**Cơ sở số liệu:** {label}.','',
        '## Câu hỏi và intuition','',
        'SNP được chọn ổn định có thể phân tách tần số genotype giữa các ancestry, cung cấp thông tin bổ sung ít bị thay thế, hoặc được ưu tiên bởi thiết kế panel ban đầu và cách phá hòa điểm. Tần suất chọn cao là tính chất của thuật toán + cohort + K, chưa chứng minh marker có chức năng sinh học hay quan hệ nhân quả.','',
        'Trong đồ án này, biomarker được hiểu thận trọng là **ứng viên marker thông tin nguồn gốc địa sinh học**. Không suy diễn thành biomarker bệnh, chủng tộc của cá nhân hoặc xét nghiệm lâm sàng.','',
        '## Phần đã triển khai','',
        '- Đếm tần suất được chọn ở K=10; mỗi classifier có panel riêng. Bảng evidence lấy trung bình tần suất của hai classifier trong từng bộ SNP, không coi đó là một panel đã được xác nhận.',
        '- MI genotype–ancestry tính trên train của từng inner fold rồi lấy trung bình. Đây là mô tả hậu nghiệm, không dùng lại để chọn K hoặc tuyên bố hiệu quả ngoài cohort.',
        '- Tần số ALT theo AFR/AMR/EAS/EUR/SAS, khoảng max−min và (H_T−H_S)/H_T với trọng số theo số cá thể. Chỉ số cuối là phân hóa heterozygosity mô tả, **không gọi là ước lượng F_ST Weir–Cockerham**.',
        '- Tương quan dosage bình phương trước/sau trừ trung bình từng superpopulation, để nhận ra tương quan do cấu trúc quần thể. Đây không phải LD r² từ haplotype đã phase; chưa điều chỉnh 26 population hay admixture.',
        '- Gọi Ensembl VEP GRCh37 cho các SNP nổi bật; lưu nguyên JSON, thời điểm truy cập và kiểm tra chromosome/position/REF/ALT trước khi diễn giải gene. Gene trong cùng vùng chỉ là annotation, không phải cơ chế được chứng minh.',
        '', '## Một số marker nổi bật','',
        '| Panel | rsID | Tần suất chọn K10 (TB 2 mô hình) | MI train (nat) | Chênh AF | Gene VEP (khớp tọa độ/allele) |',
        '|---|---|---:|---:|---:|---|']
    for r in features.sort_values('selection_frequency_K10',ascending=False).groupby('dataset').head(5).itertuples():
        gene=r.gene_symbols if r.coordinate_match == True and r.alleles_match == True else 'chưa đủ annotation khớp'
        if pd.isna(gene):gene=''
        lines.append(f'| {r.dataset} | {r.rsid} | {100*r.selection_frequency_K10:.1f}% | {r.inner_train_mi_nats:.3f} | {r.allele_frequency_range:.3f} | {gene} |')
    lines += ['', '## Trường hợp rs1426654','',
        'Tài liệu gốc của Basu Mallick và cộng sự (2013) nghiên cứu biến thể rs1426654 trong SLC24A5, lịch sử allele và khác biệt tần số giữa quần thể. Điều này đưa ra giả thuyết hợp lý cho tín hiệu ancestry nhưng không chứng minh tính ổn định của thuật toán trên cohort hiện tại. Cần đối chiếu annotation và số liệu AF trong bảng trước khi kết luận. [Bài gốc](https://pmc.ncbi.nlm.nih.gov/articles/PMC3820762/).','',
        '## Thí nghiệm tiếp theo khả thi','',
        '1. Khóa trước một panel ứng viên từ development; kiểm tra cohort ngoài hoặc leave-one-population-out, đặc biệt AMR và các population chưa thấy. Không chọn lại marker bằng nhãn test.',
        '2. Drop-one-SNP: giữ nguyên split/K/ngân sách, loại từng SNP rồi fit lại trên train; đo Δ accuracy/macro-F1 outer và việc SNP tương quan thay thế. Cần thiết kế nested lại nếu dùng kết quả để quyết định panel.',
        '3. Nhóm các SNP dư thừa thành cụm và báo stability của cụm. SNP có thể thay thế nhau nên danh sách không ổn định vẫn có accuracy ổn định.',
        '4. Dùng dữ liệu genotype độc lập đủ metadata, kiểm tra LD theo từng population/ancestry và batch/platform; chỉ sau đó cân nhắc panel thực nghiệm.',
        '', '## Giới hạn','',
        'Phân tích dùng lại cohort và các panel Kidd/Seldin đã được tuyển chọn; có ascertainment bias. 25 outer panels dùng chung nhiều cá thể, không phải 25 mẫu sinh học độc lập. AF toàn cohort chỉ dùng minh họa hậu nghiệm, không phải bằng chứng dự báo ngoài mẫu hay đầu vào của lựa chọn đặc trưng. Annotation chưa có hoặc không khớp phải giữ trạng thái thiếu, không suy đoán gene.','',
        'Mã: `src/week4_biomarker.py`; dữ liệu: `results/week4/biomarker/`; hình: `figures/week4/biomarker_allele_frequencies.png`.','',
        'Nguồn phương pháp chú giải: [Ensembl GRCh37 VEP REST](https://grch37.rest.ensembl.org/documentation/info/vep_id_get).','']
    (REPORT/'Y_TUONG_BIOMARKER.md').write_text('\n'.join(lines))
    core.atomic(OUT/'verification.json',dict(status='exploratory',provisional=provisional,basis=label,
        annotation_requested_unique_rsids=len(rsids),annotation_validated_marker_rows=int((ann.coordinate_match & ann.alleles_match).sum()),
        annotation_validated_unique_rsids=int(ann[ann.coordinate_match & ann.alleles_match].rsid.nunique()),
        marker_tables_sha256=core.digest(OUT/'marker_evidence.csv'),
        use='Post-hoc explanation only; no phenotype/clinical validation or causal inference'))
    print('BIOMARKER EVIDENCE',label,ann[['rsid','coordinate_match','alleles_match','gene_symbols']].to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provisional',action='store_true');a=p.parse_args();run(a.provisional)
