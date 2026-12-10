"""Frozen encoder + style-augmented synthetic-task head. Jupyter entry point."""
import hashlib
import json
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import compare_segmented_translocation_v3 as comparison
import probe_image_style_v11 as style
import review_reference_masks_v8 as review
from expand_normal_controls_v4 import as_head,calibrate,load_features
from probe_length_band_v5 import variants

DEFAULT_PROBES=review.ROOT/'outputs/image_style_probe_v11/20261122_034525_926730'
NEW_MODEL='F_style_augmented_fit_same_calibration'


def fit_weighted(features,rows,controls,seed):
    """Each original source/kind keeps total weight one despite extra views."""
    groups=Counter((r['source'],r['kind']) for r in rows)
    group_labels={}
    for r in rows:
        key=(r['source'],r['kind'])
        if key in group_labels and group_labels[key]!=r['label']:raise ValueError('Inconsistent group label')
        group_labels[key]=r['label']
    counts=Counter(group_labels.values())
    if set(counts)!={0,1}:raise ValueError('Both synthetic-task labels required')
    group_weight=np.asarray([1/groups[(r['source'],r['kind'])] for r in rows])
    class_factor={y:len(groups)/(2*count) for y,count in counts.items()}
    weights=group_weight*np.asarray([class_factor[r['label']] for r in rows])
    scaler=StandardScaler().fit(features,sample_weight=group_weight)
    classifier=LogisticRegression(C=.1,max_iter=2000,random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        classifier.fit(scaler.transform(features),[r['label'] for r in rows],sample_weight=weights)
    return as_head(scaler,classifier,calibrate(scaler,classifier,controls)),dict(
        base_groups=len(groups),base_label_counts=dict(counts),rows=len(rows),
        total_unbalanced_weight=float(group_weight.sum()),total_balanced_weight=float(weights.sum()))


def summarize(values,rows,threshold):
    bases={(r['cohort'],r['source'],r['kind']):v for r,v in zip(rows,values) if r['style']=='baseline'}
    results=[]
    for row,value in zip(rows,values):
        base=bases[(row['cohort'],row['source'],row['kind'])]
        results.append(row | dict(score=value,flagged=value>threshold,delta=value-base,
                                 flipped=(value>threshold)!=(base>threshold)))
    summaries={}
    for cohort,kind in sorted({(r['cohort'],r['kind']) for r in rows}):
        target=summaries.setdefault(cohort,{}).setdefault(kind,{})
        for setting in style.STYLES:
            subset=[r for r in results if (r['cohort'],r['kind'],r['style'])==(cohort,kind,setting)]
            target[setting]=dict(count=len(subset),flagged=sum(r['flagged'] for r in subset),
                flips=sum(r['flipped'] for r in subset),
                median_abs_delta=float(np.median([abs(r['delta']) for r in subset])) if subset else None)
    return dict(threshold=threshold,summary=summaries,results=results)


def run(probe_folder=DEFAULT_PROBES,limit_training_sources=None):
    """Full fit with None; a source limit is a software pilot, not a full experiment."""
    if limit_training_sources is not None and (type(limit_training_sources)is not int or limit_training_sources<1):
        raise ValueError('Use a positive source limit or None')
    probe_folder=Path(probe_folder)
    probes=json.loads((probe_folder/'report.json').read_text())
    if probes['limit_sources'] is not None or probes['attempted_validation_sources']!=37:
        raise ValueError('Use the full v11 probe run')
    result_file=Path(probes['input_review_result'])
    if review.sha256(result_file)!=probes['review_sha256']:raise ValueError('Reviewed result changed')
    store=review.ReviewStore(result_file.parent)
    audit,training_folder,segmentation=review.context(store.manifest['audit_folder'])
    if audit['head_sha256']!=probes['head_sha256']:raise ValueError('Probe model changed')
    training=json.loads((training_folder/'report.json').read_text())
    if training['limit_training_sources'] is not None:raise ValueError('Use full baseline training')
    expansion_folder=Path(training['input_expansion'])
    expansion=json.loads((expansion_folder/'report.json').read_text())
    baseline=json.loads((Path(expansion['input_comparison'])/'report.json').read_text())
    x,base_rows=load_features(expansion_folder/'expanded_fit.npz')
    calibration,cal_rows=load_features(expansion_folder/'expanded_calibration.npz')
    controls=calibration[[r['label']==0 for r in cal_rows]]
    with np.load(training_folder/'additional_features.npz',allow_pickle=False) as f:
        lengths,shapes=f['length_features'].copy(),f['shape_features'].copy()
        length_names,shape_names=list(map(str,f['length_sources'])),list(map(str,f['shape_sources']))
    extra_rows=[dict(source=n,kind='length_only',label=0) for n in length_names]
    extra_rows += [dict(source=n,kind='shape_preserved_exchange',label=1) for n in shape_names]
    x=np.vstack((x,lengths,shapes));base_rows+=extra_rows
    lookup={(r['source'],r['kind']):i for i,r in enumerate(base_rows)}
    if len(lookup)!=len(base_rows):raise ValueError('Duplicate base training group')
    fit_names=set(training['training_sources']);cal_names=set(training['calibration_sources'])
    if {r['source'] for r in base_rows}!=fit_names or {r['source'] for r in cal_rows}!=cal_names or fit_names&cal_names:
        raise ValueError('Training/calibration population changed')
    with np.load(probe_folder/'features.npz',allow_pickle=False) as f:
        eval_x=f['features'].copy()
        eval_rows=[dict(source=str(n),kind=str(k),style=str(s),cohort=str(c))
                   for n,k,s,c in zip(f['sources'],f['kinds'],f['styles'],f['cohorts'])]
    if len(eval_rows)!=len(probes['results']):raise ValueError('Probe rows changed')
    for row,saved in zip(eval_rows,probes['results']):
        if any(row[k]!=saved[k] for k in row):raise ValueError('Probe order changed')
        row['mask_review_needed']=saved['mask_review_needed']
    if (fit_names|cal_names)&{r['source'] for r in eval_rows}:raise ValueError('Evaluation source leakage')
    with np.load(training_folder/f'{review.MODEL}_head.npz',allow_pickle=False) as f:
        old_head={k:f[k].copy() for k in f.files}
    old_scores=[review.score(v,old_head) for v in eval_x]
    if not np.allclose(old_scores,[r['score'] for r in probes['results']],atol=.02):
        raise ValueError('E probe scores do not reproduce')
    # Reproduce the unaugmented fitting path before adding any image conditions.
    reproduced,_=fit_weighted(x,base_rows,controls,baseline['seed'])
    if not np.allclose([review.score(v,reproduced) for v in eval_x],old_scores,atol=.03):
        raise ValueError('Weighted fitting does not reproduce baseline E')
    selected=sorted(fit_names)
    if limit_training_sources is not None:selected=selected[:limit_training_sources]
    cases={c['path'].name:c for c in comparison.synth.original.load_normal_cases('train')}
    recipe=dict(encoder=training['encoder_checkpoint_sha256'],segmentation=training['segmentation_checkpoint_sha256'],
        seed=baseline['seed'],styles=list(style.STYLES),
        code_sha256={name:review.sha256(review.ROOT/'work'/name) for name in
            ('train_style_controls_v12.py','probe_image_style_v11.py','probe_length_band_v5.py',
             'synthetic_pair_v2.py','compare_segmented_translocation_v3.py','train_synthetic_pair_v2.py')})
    recipe_id=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()[:20]
    cache_folder=review.ROOT/'outputs/style_training_cache_v12'/recipe_id
    cache_folder.mkdir(parents=True,exist_ok=True)
    predictor=encoder=None
    augmented,aug_rows,exclusions=[],[],[]
    for name in tqdm(selected,desc='TRAIN-only style features (resume cached sources)'):
        case=cases[name];digest=review.sha256(case['path'])
        if baseline['source_hashes'].get(digest)!={'source':name,'split':'train'}:raise ValueError('Training image changed')
        kinds=[r['kind'] for r in base_rows if r['source']==name]
        source_key=hashlib.sha256((name+digest+','.join(kinds)).encode()).hexdigest()
        cache_file=cache_folder/f'{source_key}.npz'
        if cache_file.exists():
            with np.load(cache_file,allow_pickle=False) as f:
                values=f['features'].copy();metadata=json.loads(str(f['metadata']))
            if metadata['source_sha256']!=digest or metadata['recipe']!=recipe_id:raise ValueError('Cache identity changed')
        else:
            if predictor is None:predictor,encoder=review.Predictor(segmentation),review.ImageFeatures()
            operations,_=comparison.prepare_case(case,predictor)
            generated,meta={},{}
            for arm in comparison.ARMS:
                generated[arm],meta[arm]=comparison.synth.make_triplet(case,baseline['seed'],prepare_fn=operations[arm])
            if generated['learned'] is None:raise ValueError(f'Training preparation changed: {name}')
            prepared=variants(generated['learned'],meta['learned'])
            side=max(meta[a]['canvas_side'] for a in comparison.ARMS if generated[a] is not None)
            values=[];records=[];skipped=[]
            for kind in kinds:
                if any(max(p['gray'].shape)>side for p in prepared[kind]):raise ValueError('Would clip baseline canvas')
                pictures=[encoder.transform.transforms[0](im) for im in review.synth.images(prepared[kind],side)]
                value=encoder(pictures)
                if not np.allclose(value,x[lookup[(name,kind)]],atol=.002,rtol=.01):
                    raise ValueError(f'Training baseline changed: {name}/{kind}')
                for setting in style.STYLES[1:]:
                    changed=style.change(pictures,setting)
                    if changed is None:
                        skipped.append(dict(source=name,kind=kind,style=setting,reason='would_clip_foreground'));continue
                    values.append(encoder(changed))
                    records.append(dict(source=name,kind=kind,style=setting,label=base_rows[lookup[(name,kind)]]['label']))
            values=np.asarray(values,dtype=np.float32).reshape(-1,2048)
            metadata=dict(source=name,source_sha256=digest,recipe=recipe_id,rows=records,exclusions=skipped)
            temp=cache_file.with_suffix('.tmp')
            with temp.open('wb') as stream:np.savez_compressed(stream,features=values,metadata=json.dumps(metadata))
            temp.replace(cache_file)
        for r in metadata['rows']:
            if r['source']!=name or (name,r['kind']) not in lookup or r['label']!=base_rows[lookup[(name,r['kind'])]]['label']:
                raise ValueError('Cached training labels changed')
        if len(values)!=len(metadata['rows']):raise ValueError('Feature cache row mismatch')
        augmented.append(values);aug_rows+=metadata['rows'];exclusions+=metadata['exclusions']
    augmented=np.vstack(augmented)
    all_rows=[r|dict(style='baseline') for r in base_rows]+aug_rows
    new_head,weight_audit=fit_weighted(np.vstack((x,augmented)),all_rows,controls,baseline['seed'])
    evaluations={}
    for name,head in [(review.MODEL,old_head),(NEW_MODEL,new_head)]:
        values=[review.score(v,head) for v in eval_x]
        evaluations[name]=summarize(values,eval_rows,float(head['threshold']))
    report=dict(purpose='style_augmented_synthetic_head_development_comparison',
        limit_training_sources=limit_training_sources,augmented_sources=len(selected),training_sources=sorted(fit_names),
        calibration_sources=sorted(cal_names),styles=list(style.STYLES),base_training_rows=len(base_rows),
        augmented_rows=len(aug_rows),weight_audit=weight_audit,cache_folder=str(cache_folder.resolve()),recipe=recipe,
        input_probe_folder=str(probe_folder.resolve()),input_probe_sha256=review.sha256(probe_folder/'report.json'),
        input_training=str(training_folder.resolve()),baseline_head_sha256=audit['head_sha256'],
        exclusions=exclusions,evaluations=evaluations,
        fixed_parameters=dict(C=.1,calibration='same original/sham calibration controls, 95percentile higher',
            calibration_control_rows=len(controls),weighting='one unit per original source/kind, balanced label totals'),
        limitations=['Labels denote synthetic interventions, not clinical normal or t(9;22) truth',
            'Only fit sources are augmented; calibration remains unchanged; validation/reference inputs never fitted',
            'Head F is newly fitted; its threshold comes from the same calibration policy, no manual lowering',
            'Geometric and resolution interventions alter information; invariance is a research assumption',
            'Validation37 and selected missed references3 are reused development data; no independent clinical claims',
            'Frozen encoder previously saw TVG training sources; patient independence unknown',
            'No automatic model selection or website deployment'])
    folder=review.ROOT/'outputs/style_training_v12'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/f'{NEW_MODEL}_head.npz',**new_head)
    (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('TRAIN augmented sources:',len(selected),'/',len(fit_names),'| added feature rows:',len(aug_rows))
    for name,evaluation in evaluations.items():
        print(name,'threshold',round(evaluation['threshold'],3))
        for setting in style.STYLES:
            print(setting,{k:f'{evaluation["summary"]["validation"][k][setting]["flagged"]}/{evaluation["summary"]["validation"][k][setting]["count"]} flags, '
                             f'{evaluation["summary"]["validation"][k][setting]["flips"]} flips' for k in style.KINDS})
        print('Reviewed reference baseline:',{r['source']:round(r['score'],3) for r in evaluation['results']
            if r['cohort']=='reviewed_reference' and r['style']=='baseline'})
    print('Saved:',folder)
    return report,folder
