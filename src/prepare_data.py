"""Extract Kidd/Seldin from the user's already-crawled repository.
FROG files define panel membership; PLINK raw contains individual genotypes.
A fixed encoding schema harmonizes counted alleles without learning from labels.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def encode_call(call,ref,alt):
    """Utility for validating diploid allele calls against a fixed schema."""
    if pd.isna(call) or str(call) in ('','--','NN','00','./.','.|.'):return np.nan
    call=str(call).upper().replace('/','').replace('|','')
    if len(call)!=2 or any(a not in (ref,alt) for a in call):raise ValueError(f'Invalid genotype {call!r}')
    return float(call.count(alt))

def harmonize_dosage(values,counted,ref,alt):
    a=np.asarray(values,dtype=float)
    if not np.isin(a[~np.isnan(a)],[0,1,2]).all():raise ValueError('Dosage outside 0/1/2')
    if counted==alt:return a.copy()
    if counted==ref:return 2-a
    raise ValueError(f'Counted allele {counted} not in schema {ref}/{alt}')

def prepare():
    src=ROOT/'data/source_repo';out=ROOT/'data/processed';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((src/'manifest.json').read_text())
    for f in manifest['files']:
        assert hashlib.sha256((src/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
    raw=pd.read_csv(src/'data/aims_dosage_192.raw',sep=r'\s+').set_index('IID').sort_index()
    full=pd.read_csv(src/'data/processed/matrix_192_superpop.csv').set_index('IID').loc[raw.index]
    mapping=json.loads((src/'data/processed/snp_mapping_192.json').read_text())
    meta=pd.read_csv(src/'data/metadata.ped',sep='\t').set_index('Individual ID').loc[raw.index]
    assert raw.index.is_unique and full.index.is_unique and len(raw)==2504
    for c in ['Population','Super_Population','Gender']:assert full[c].tolist()==meta[c].tolist()
    samples=full[['Population','Super_Population','Gender']].reset_index().rename(columns={'IID':'sample','Population':'population','Super_Population':'superpopulation','Gender':'gender'})
    stats=[];coverage=[];orientation=[]
    for panel,nominal in [('kidd',55),('seldin',128)]:
        definitions=pd.read_csv(src/f'data/reference/FROGAncestryCalc/SNPInfo/{nominal}_aisnps_alleles.txt',sep='\t')
        expected=set(definitions.dbSNP_rsnumber);assert len(expected)==nominal
        available=expected&set(mapping);missing=sorted(expected-available)
        schema=pd.read_csv(ROOT/f'data/encoding_schema/{panel}.csv')
        assert set(schema.rsid)==available,'Encoding schema does not cover this dataset version'
        columns={'sample':raw.index}
        for r in schema.itertuples(index=False):
            m=mapping[r.rsid];assert m['coord']==f'{r.chromosome}:{r.position}'
            col=m['coord']+'_'+m['counted_allele'];v=raw[col].to_numpy(float)
            assert np.array_equal(v,full[r.rsid].to_numpy(float),equal_nan=True),r.rsid
            columns[r.rsid]=harmonize_dosage(v,m['counted_allele'],r.ref,r.alt)
            orientation.append(dict(dataset=panel,rsid=r.rsid,source_counted_allele=m['counted_allele'],normalized_counted_allele=r.alt,flipped=m['counted_allele']!=r.alt,source_column=col))
        x=pd.DataFrame(columns)
        x.to_csv(out/f'{panel}_dosage.csv',index=False);schema.to_csv(out/f'{panel}_markers.csv',index=False)
        vals=x.drop(columns='sample');stats.append(dict(dataset=panel,n_samples=len(x),nominal_snps=nominal,n_snps=len(available),missing_cells=int(vals.isna().sum().sum()),duplicate_ids=int(x['sample'].duplicated().sum()),duplicate_genotype_rows=int(vals.duplicated().sum()),n_populations=samples.population.nunique(),n_classes=samples.superpopulation.nunique(),biallelic_snps=len(available)))
        coverage.append(dict(dataset=panel,nominal=nominal,available=len(available),missing_rsids=missing))
    samples.to_csv(out/'samples.csv',index=False)
    pd.DataFrame(stats).to_csv(ROOT/'results/data_summary.csv',index=False)
    samples.groupby(['superpopulation','population']).size().rename('n').to_csv(ROOT/'results/population_counts.csv')
    samples.groupby('superpopulation').size().rename('n').to_csv(ROOT/'results/class_counts.csv')
    pd.DataFrame(orientation).to_csv(ROOT/'results/allele_harmonization.csv',index=False)
    (ROOT/'results/source_coverage.json').write_text(json.dumps(dict(repository=manifest['repo'],commit=manifest['commit'],panels=coverage),indent=2))
    previous=ROOT/'results/input_hashes_before_source_change.json'
    if previous.exists():
        hashes=json.loads(previous.read_text());comparison={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in hashes.items()}
        assert all(comparison.values()),'Inputs changed: existing experiments must not be reused'
        (ROOT/'results/source_equivalence.json').write_text(json.dumps(dict(status='exact_match',checks=comparison,note='User repository genotypes reconstructed independently from PLINK raw; normalized inputs match the reference input hashes. This verifies data provenance only. The corrected exhaustive-pair algorithm is rerun independently for both classifiers.'),indent=2))
    print(pd.DataFrame(stats).to_string(index=False));print('Repository:',manifest['repo'],manifest['commit'])
if __name__=='__main__':prepare()
