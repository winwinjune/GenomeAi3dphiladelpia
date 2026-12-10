"""Fixed-input descriptive comparison, not a new classifier or clinical OOD test."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import review_reference_masks_v8 as review
from audit_reference_misses_v7 import contributions
from expand_normal_controls_v4 import load_features

DEFAULT_RESULT = review.DEFAULT_AUDIT/'manual_review_v8/rescore_20261122_025442_283695.json'


def nearest(query, bank, names, k=5):
    """Cosine distances to distinct source photos, with explicit zero-norm rejection."""
    norms = np.linalg.norm(bank,axis=1)
    norm = np.linalg.norm(query)
    if norm<1e-8 or np.any(norms<1e-8):
        raise ValueError('Zero pair-difference vector; cosine is undefined')
    if len(names)!=len(set(names)):
        raise ValueError('Neighbor pool must contain one feature per source')
    distances = np.clip(1-(bank@query)/(norms*norm),0,2)
    indices = np.argsort(distances)[:k]
    if len(indices)<k:raise ValueError('Not enough distinct source photos')
    return dict(mean5=float(distances[indices].mean()),
                neighbors=[dict(source=names[i],distance=float(distances[i])) for i in indices])


def run(result_file=DEFAULT_RESULT):
    result_file = Path(result_file)
    result = json.loads(result_file.read_text())
    if result['status']!='complete':raise ValueError('Finish manual review first')
    store = review.ReviewStore(result_file.parent)
    audit,training_folder,_ = review.context(store.manifest['audit_folder'])
    training = json.loads((training_folder/'report.json').read_text())
    if result['head_sha256']!=audit['head_sha256']:
        raise ValueError('Head identity mismatch')
    with np.load(training_folder/f'{review.MODEL}_head.npz',allow_pickle=False) as f:
        head = {k:f[k].copy() for k in f.files}
    expansion = Path(training['input_expansion'])
    base,base_rows = load_features(expansion/'expanded_fit.npz')
    calibration,cal_rows = load_features(expansion/'expanded_calibration.npz')
    with np.load(training_folder/'additional_features.npz',allow_pickle=False) as f:
        shape = f['shape_features'].copy()
        shape_names = list(map(str,f['shape_sources']))
    positive_names = {r['source'] for r in base_rows if r['kind']=='cross_exchange'}
    if set(shape_names)!=positive_names:raise ValueError('Positive source pools differ')
    pools = {}
    for pool,kind,restricted in [('normal_matched89','original',True),
                                  ('normal_all473','original',False),
                                  ('cross_exchange89','cross_exchange',True)]:
        indices = [i for i,r in enumerate(base_rows) if r['kind']==kind and
                   (not restricted or r['source'] in positive_names)]
        pools[pool] = base[indices],[base_rows[i]['source'] for i in indices]
    pools['shape_exchange89'] = shape,shape_names
    cal_indices = [i for i,r in enumerate(cal_rows) if r['kind']=='original']
    cal_x = calibration[cal_indices]
    cal_names = [cal_rows[i]['source'] for i in cal_indices]
    fit_names = {r['source'] for r in base_rows}
    if fit_names & set(cal_names):raise ValueError('Fit/calibration source overlap')
    encoder = review.ImageFeatures()
    corrected,reference_names = [],[]
    for case in result['cases']:
        versions = {v['id']:v for v in case['mask_versions']}
        tasks = [t for t in store.catalog.values() if t['source']==case['source']]
        tasks.sort(key=lambda t:(int(t['number']),t['index']))
        if len(tasks)!=4 or set(versions)!={t['id'] for t in tasks}:
            raise ValueError('Expected four locked mask versions')
        pieces = []
        for task in tasks:
            if review.sha256(task['path'])!=task['source_sha256']:
                raise ValueError('Source image changed')
            version = versions[task['id']]
            if Path(version['mask_file']).name!=version['mask_file']:
                raise ValueError('Invalid version filename')
            path = store.folder/'records'/task['id']/version['mask_file']
            if review.sha256(path)!=version['mask_sha256']:
                raise ValueError('Locked mask changed')
            with Image.open(path) as image:mask=np.asarray(image)>0
            with Image.open(task['path']) as image:
                gray=np.asarray(image.crop(task['bounds']).convert('L'),dtype=np.float32)
            if mask.shape!=gray.shape:raise ValueError('Mask coordinates changed')
            piece = review.upright_mask(gray,mask)
            if piece is None:raise ValueError('Cannot rotate reviewed mask')
            pieces.append(piece)
        side = store.manifest['canvas_sides'][case['source']]
        if any(max(p['gray'].shape)>side for p in pieces):raise ValueError('Would clip fixed input')
        feature = encoder(review.synth.images(pieces,side))
        if not np.isclose(review.score(feature,head),case['after'],atol=.02):
            raise ValueError('Locked reviewed score does not reproduce')
        corrected.append(feature);reference_names.append(case['source'])
    corrected = np.asarray(corrected)
    rows,cal_distributions = [],{}
    for view,part in [('both',slice(None)),('chr9',slice(0,1024)),('chr22',slice(1024,None))]:
        cal_distributions[view]={}
        for pool,(bank,names) in pools.items():
            values = np.asarray([nearest(x[part],bank[:,part],names)['mean5'] for x in cal_x])
            cal_distributions[view][pool]=values
        for name,feature in zip(reference_names,corrected):
            distances = {}
            for pool,(bank,names) in pools.items():
                measured = nearest(feature[part],bank[:,part],names)
                normal_values = cal_distributions[view][pool]
                measured['calibration_normal_percentile'] = float(100*np.mean(normal_values<=measured['mean5']))
                measured['calibration_normal_median'] = float(np.median(normal_values))
                distances[pool]=measured
            rows.append(dict(source=name,view=view,distances=distances))
    folder = review.ROOT/'outputs/reference_feature_comparison_v9'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    report = dict(input_review_result=str(result_file.resolve()),input_review_sha256=review.sha256(result_file),
        head_sha256=audit['head_sha256'],pool_counts={k:len(v[1]) for k,v in pools.items()},
        feature_cache_sha256={str(p):review.sha256(p) for p in
            (expansion/'expanded_fit.npz',expansion/'expanded_calibration.npz',training_folder/'additional_features.npz')},
        calibration_sources=len(cal_names),results=rows,
        linear_terms={n:contributions(x,head) for n,x in zip(reference_names,corrected)},
        limitations=['Cosine geometry of absolute paired encoder differences, not calibrated confidence',
            'Matched89 pools use the same source population; all473 is unequal-size context only',
            'Calibration118 is reused and the encoder previously saw TVG training sources',
            'Only three repeatedly examined references, no independent clinical validation',
            'Distance differences do not identify the cause of a miss or prove biological similarity',
            'No fitting, new threshold, automated OOD decision, or website deployment'])
    (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(folder/'reviewed_features.npz',features=corrected,sources=np.asarray(reference_names))
    _plot(rows,cal_distributions,folder)
    for row in rows:
        if row['view']!='both':continue
        d=row['distances']
        print(row['source'],'| normal',round(d['normal_matched89']['mean5'],3),
              '| exchange',round(d['cross_exchange89']['mean5'],3),
              '| shape exchange',round(d['shape_exchange89']['mean5'],3),
              '| normal-distance percentile',round(d['normal_matched89']['calibration_normal_percentile'],1))
    print('Saved:',folder)
    return report,folder


def _plot(rows,distributions,folder):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    pools=['normal_matched89','cross_exchange89','shape_exchange89']
    for ax,pool in zip(axes,pools):
        values=distributions['both'][pool]
        ax.hist(values,bins=15,color='#cbd5e1',label='118 calibration originals')
        for row,color in zip([r for r in rows if r['view']=='both'],['#2563eb','#e87924','#a855f7']):
            ax.axvline(row['distances'][pool]['mean5'],color=color,label=row['source'])
        ax.set_title(pool);ax.set_xlabel('Mean cosine distance to 5 source photos')
    axes[0].set_ylabel('Calibration photo count')
    axes[-1].legend(fontsize=6)
    fig.suptitle('Descriptive feature distances; not diagnostic confidence')
    fig.tight_layout();fig.savefig(folder/'distances.png',dpi=150);plt.close(fig)


def show(folder):
    from IPython.display import display,Image as DisplayImage
    display(DisplayImage(filename=str(Path(folder)/'distances.png')))
