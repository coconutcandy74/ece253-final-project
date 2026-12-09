"""Independently validate a 17-method combined-ablation result archive.

This reads archived predictions and metrics only; no OCR or model is run.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

CONDITIONS = ['under_blur5', 'under_blur9', 'under_blur15',
              'over_blur5', 'over_blur9', 'over_blur15']
NEW = ['abl_A_W', 'abl_W_A', 'abl_C_M', 'abl_M_C']
ORDERS = {'E_D': ['conv_E_D', 'abl_A_W', 'abl_C_M', 'prop_E_D'],
          'D_E': ['conv_D_E', 'abl_W_A', 'abl_M_C', 'prop_D_E']}
LABELS = {'conv_E_D': 'CLAHE → Wiener', 'abl_A_W': 'Adaptive → Wiener',
 'abl_C_M': 'CLAHE → Modified', 'prop_E_D': 'Adaptive → Modified',
 'conv_D_E': 'Wiener → CLAHE', 'abl_W_A': 'Wiener → Adaptive',
 'abl_M_C': 'Modified → CLAHE', 'prop_D_E': 'Modified → Adaptive'}
GROUPS = ['All', 'ICDAR', 'Personal', 'Development', 'Test']
WKEY = ['scene', 'condition', 'method', 'word_idx']
IKEY = ['scene', 'condition', 'method']
SKEY = ['group', 'condition', 'method']


def ensure(condition, message):
    if not bool(condition):
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def edit_distance(a, b):
    costs = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nxt = [i]
        for j, cb in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, costs[j] + 1, costs[j-1] + (ca != cb)))
        costs = nxt
    return costs[-1]


def group_rows(frame, group):
    if group == 'All':
        return frame
    if group in ('ICDAR', 'Personal'):
        return frame[frame.dataset == group]
    return frame[frame.split == group.lower()]


def same_frame(actual, expected, keys, label):
    a, b = actual.set_index(keys).sort_index(), expected.set_index(keys).sort_index()
    ensure(a.index.equals(b.index), f'{label}: keys differ')
    for col in b.columns:
        ensure(col in a, f'{label}: missing column {col}')
        if pd.api.types.is_numeric_dtype(b[col]):
            ensure(np.allclose(a[col], b[col], rtol=0, atol=1e-9, equal_nan=True),
                   f'{label}: numeric values differ in {col}')
        else:
            ensure(a[col].equals(b[col]), f'{label}: text values differ in {col}')


def audit(root, repo):
    read_words = lambda name: pd.read_csv(root/name, keep_default_na=False, dtype={'gt':str,'pred':str})
    words = read_words('extended_word_results.csv')
    new_words = read_words('ablation_word_results.csv')
    metrics = pd.read_csv(root/'extended_image_metrics.csv')
    new_metrics = pd.read_csv(root/'ablation_image_metrics.csv')
    manifest = pd.read_csv(root/'ablation_manifest.csv')
    summary = pd.read_csv(root/'extended_summary.csv')
    contributions = pd.read_csv(root/'modification_contributions.csv')
    counts = {'ablation_manifest.csv':504, 'ablation_word_results.csv':2136,
              'ablation_image_metrics.csv':504, 'extended_word_results.csv':9078,
              'extended_image_metrics.csv':2142, 'extended_summary.csv':510,
              'modification_contributions.csv':120}
    for name, count in counts.items():
        ensure(len(pd.read_csv(root/name,keep_default_na=False))==count, f'{name}: row count')
    for frame, keys in [(words,WKEY),(new_words,WKEY),(metrics,IKEY),(new_metrics,IKEY),
                        (manifest,IKEY),(summary,SKEY)]:
        ensure(not frame.duplicated(keys).any(), f'Duplicate keys: {keys}')
    ensure(words.method.nunique()==17 and set(new_words.method)==set(NEW), 'Method coverage')
    for frame, n in [(words,89),(new_words,89),(metrics,21),(new_metrics,21),(manifest,21)]:
        ensure(set(frame.condition)==set(CONDITIONS), 'Condition coverage')
        ensure((frame.groupby(['method','condition']).size()==n).all(), 'Group coverage')
    same_frame(words[words.method.isin(NEW)],new_words,WKEY,'New word records in extended file')
    same_frame(metrics[metrics.method.isin(NEW)],new_metrics,IKEY,'New image metrics in extended file')
    old_words=pd.read_csv(repo/'results/combined_artifacts/combined_word_results.csv',
                          keep_default_na=False,dtype={'gt':str,'pred':str})
    old_metrics=pd.read_csv(repo/'results/combined_artifacts/combined_image_metrics.csv')
    same_frame(words[~words.method.isin(NEW)],old_words,WKEY,'Original 6942 word records')
    same_frame(metrics[~metrics.method.isin(NEW)],old_metrics,IKEY,'Original 1638 image records')
    old_methods=set(old_words.method)
    ensure(set(words.method)==old_methods|set(NEW), 'Unexpected extended methods')
    base=old_words[old_words.method=='untreated'][['scene','condition','word_idx','gt']]
    check=words.merge(base,on=['scene','condition','word_idx'],suffixes=('','_base'),
                      how='left',validate='many_to_one',indicator=True)
    ensure((check['_merge']=='both').all() and (check['gt']==check['gt_base']).all(), 'Ground truth alignment')
    original_manifest=pd.read_csv(repo/'results/combined_artifacts/combined_manifest.csv')
    for frame in [words,metrics,manifest]:
        check=frame.merge(original_manifest,on=['scene','condition'],suffixes=('','_base'),
                           how='left',validate='many_to_one',indicator=True)
        ensure((check['_merge']=='both').all(), 'Manifest alignment')
        for field in ['dataset','split','exposure','exposure_ev','blur_length']:
            ensure((check[field]==check[field+'_base']).all(), f'Metadata changed: {field}')
        if 'psf_angle' in frame:
            ensure(np.allclose(check.psf_angle,check.psf_angle_base,rtol=0,atol=1e-10),'PSF angles changed')
    ensure(np.isfinite(manifest.runtime_ms).all() and (manifest.runtime_ms>=0).all(), 'Invalid runtime')
    same_frame(new_metrics[IKEY+['runtime_ms']],manifest[IKEY+['runtime_ms']],IKEY,'Runtime records')
    words['recomputed_correct']=words['gt']==words['pred']
    words['recomputed_edits']=[edit_distance(g,p) for g,p in zip(words['gt'],words['pred'])]
    words['recomputed_length']=words['gt'].str.len()
    for col, calc in [('correct','recomputed_correct'),('edit_distance','recomputed_edits'),('gt_length','recomputed_length')]:
        if col in words:
            ensure((words[col]==words[calc]).all(), f'Derived word field differs: {col}')
    records=[]
    for group in GROUPS:
        w=group_rows(words,group); m=group_rows(metrics,group)
        for (condition,method),r in w.groupby(['condition','method']):
            q=m[(m.condition==condition)&(m.method==method)]
            records.append(dict(group=group,condition=condition,method=method,
                exposure=r.exposure.iloc[0],exposure_ev=r.exposure_ev.iloc[0],
                blur_length=r.blur_length.iloc[0],scenes=r.scene.nunique(),words=len(r),
                word_accuracy=100*r.recomputed_correct.mean(),
                CER=100*r.recomputed_edits.sum()/r.recomputed_length.sum(),
                scene_accuracy=100*r.groupby('scene').recomputed_correct.mean().mean(),
                PSNR=q.PSNR.mean(),SSIM=q.SSIM.mean(),runtime_ms=q.runtime_ms.mean()))
    recalculated=pd.DataFrame(records)
    b=recalculated[recalculated.method=='untreated'][['group','condition','word_accuracy']].rename(
        columns={'word_accuracy':'baseline_accuracy'})
    recalculated=recalculated.merge(b,on=['group','condition'],validate='many_to_one')
    recalculated['delta_accuracy_pp']=recalculated.word_accuracy-recalculated.baseline_accuracy
    same_frame(summary,recalculated,SKEY,'All 510 aggregate rows')
    contrasts=[('E_D','Adaptive CLAHE','Modified Wiener','abl_C_M','prop_E_D'),
       ('E_D','Modified Wiener','Adaptive CLAHE','abl_A_W','prop_E_D'),
       ('D_E','Adaptive CLAHE','Modified Wiener','abl_M_C','prop_D_E'),
       ('D_E','Modified Wiener','Adaptive CLAHE','abl_W_A','prop_D_E')]
    lookup=recalculated.set_index(SKEY)
    con=[]
    for group in GROUPS:
        for condition in CONDITIONS:
            for order,mod,fixed,before,after in contrasts:
                x,y=lookup.loc[(group,condition,before)],lookup.loc[(group,condition,after)]
                con.append(dict(group=group,condition=condition,order=order,modification=mod,
                    fixed_stage=fixed,without_method=before,with_method=after,
                    without_accuracy=x.word_accuracy,with_accuracy=y.word_accuracy,
                    accuracy_gain_pp=y.word_accuracy-x.word_accuracy,CER_reduction_pp=x.CER-y.CER,
                    scene_accuracy_gain_pp=y.scene_accuracy-x.scene_accuracy,
                    PSNR_gain=y.PSNR-x.PSNR,SSIM_gain=y.SSIM-x.SSIM))
    same_frame(contributions,pd.DataFrame(con),['group','condition','order','modification'],
               'All 120 conditional contributions')
    table_count=0
    for group in GROUPS:
        sub=recalculated[recalculated.group==group]
        for order,methods in ORDERS.items():
            for metric in ['word_accuracy','CER','scene_accuracy','PSNR','SSIM','runtime_ms','delta_accuracy_pp']:
                expected=sub.pivot(index='method',columns='condition',values=metric).reindex(
                    index=methods,columns=CONDITIONS).rename(index=LABELS)
                actual=pd.read_csv(root/'tables'/f'{group.lower()}_{order}_{metric}.csv',index_col=0)
                ensure(list(actual.index)==list(expected.index) and list(actual.columns)==list(expected.columns),
                       'Table labels or order changed')
                ensure(np.allclose(actual.values,expected.values,rtol=0,atol=1e-9,equal_nan=True),'Table metric differs')
                table_count+=1
    ensure(len(list((root/'figures').glob('*.png')))==8 and len(list((root/'figures').glob('*.pdf')))==8,
           'Expected 8 PNG and 8 PDF figures')
    protocol=json.loads((root/'ablation_protocol.json').read_text())
    cache=json.loads((root/'cache_validation.json').read_text())
    for name,sha in protocol['script_sha256'].items():
        ensure(digest(repo/'scripts'/name)==sha, f'Script hash differs: {name}')
    for original_path,sha in protocol['original_file_sha256'].items():
        relative=original_path.split('/results/',1)[1]
        ensure(digest(repo/'results'/relative)==sha, f'Original file hash differs: {relative}')
    ann=protocol['eligible_annotations']
    ensure(len(ann)==89 and len(protocol['reference_pixel_sha256'])==21 and
           len(protocol['degraded_image_pixel_sha256'])==126,'Fingerprint coverage')
    scenes=list(dict.fromkeys(a['scene'] for a in ann))
    gt_records=[dict(scene=s,condition=c,word_idx=a['word_idx'],gt=a['gt'])
                for s in scenes for c in CONDITIONS for a in ann if a['scene']==s]
    payload=dict(inputs=protocol['degraded_image_pixel_sha256'], references=protocol['reference_pixel_sha256'],
        annotations=ann,scripts=protocol['script_sha256'],combined_protocol=protocol['combined_protocol'],
        restoration_protocol=protocol['restoration_protocol'],words=gt_records)
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    ensure(fingerprint==protocol['input_fingerprint']==cache['input_fingerprint'],'Input fingerprint differs')
    ensure(protocol['tesseract_version']=='5.5.1','OCR version differs')
    ensure(protocol['generation_commit']==protocol['current_script_commit']==cache['generation_commit'],
           'Generation revision differs')
    ensure(protocol['restoration_reused'] is False and cache['restoration_reused'] is False,
           'Generation/reuse flags disagree')
    interactions=[]
    for group in GROUPS:
        for condition in CONDITIONS:
            for order,methods in ORDERS.items():
                v=[lookup.loc[(group,condition,m)].word_accuracy for m in methods]
                interactions.append(dict(group=group,condition=condition,order=order,
                    interaction_accuracy_pp=v[3]-v[1]-v[2]+v[0]))
    paired=[]
    for group in GROUPS:
        w=group_rows(words,group)
        for condition in CONDITIONS:
            table=w[w.condition==condition].pivot(index=['scene','word_idx'],columns='method',values='recomputed_correct')
            for order,mod,fixed,before,after in contrasts:
                rescued=int((~table[before]&table[after]).sum())
                broken=int((table[before]&~table[after]).sum())
                paired.append(dict(group=group,condition=condition,order=order,modification=mod,
                    rescued=rescued,broken=broken,net_words=rescued-broken))
    return dict(status='PASS',counts=counts,old_word_records_preserved=6942,
       old_image_records_preserved=1638,summary_rows_recomputed=510,contributions_recomputed=120,
       comparison_tables_checked=table_count,figures_present=16,
       source_commit=protocol['current_script_commit'],source_scripts_and_original_hashes='PASS',
       input_fingerprint='PASS',tesseract_version=protocol['tesseract_version'],
       opencv_version=protocol['opencv_version'],numpy_version=protocol['numpy_version'],
       restoration_reused=protocol['restoration_reused'],input_source=protocol['original_input_source'],
       limitations=['Restored/degraded image binaries are not included in this export; pixel hashes cannot be independently verified from this ZIP alone.',
                    'New hybrid runs reuse the original controls from a different session; software versions and timing scopes are not a matched latency benchmark.',
                    'The compound evaluation subset is not strictly independent.']),pd.DataFrame(paired),pd.DataFrame(interactions)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result,paired,interactions=audit(args.results,args.repo)
    print(json.dumps(result,indent=2))
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n')
        paired.to_csv(args.out/'paired_modification_changes.csv',index=False)
        interactions.to_csv(args.out/'factorial_interactions.csv',index=False)
