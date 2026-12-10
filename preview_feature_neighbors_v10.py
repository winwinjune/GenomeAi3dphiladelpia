"""Recreate actual fixed-canvas inputs for nearest-neighbor inspection only."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import compare_segmented_translocation_v3 as comparison
import review_reference_masks_v8 as review
from expand_normal_controls_v4 import load_features
from probe_length_band_v5 import variants

DEFAULT_FOLDER=review.ROOT/'outputs/reference_feature_comparison_v9/20261122_025706_920783'


def run(comparison_folder=DEFAULT_FOLDER):
    comparison_folder=Path(comparison_folder)
    previous=json.loads((comparison_folder/'report.json').read_text())
    result_file=Path(previous['input_review_result'])
    if review.sha256(result_file)!=previous['input_review_sha256']:
        raise ValueError('Reviewed result changed')
    result=json.loads(result_file.read_text())
    store=review.ReviewStore(result_file.parent)
    audit,training_folder,segmentation=review.context(store.manifest['audit_folder'])
    if audit['head_sha256']!=previous['head_sha256']:raise ValueError('Head changed')
    training=json.loads((training_folder/'report.json').read_text())
    expansion=Path(training['input_expansion'])
    expansion_report=json.loads((expansion/'report.json').read_text())
    baseline=json.loads((Path(expansion_report['input_comparison'])/'report.json').read_text())
    x,rows=load_features(expansion/'expanded_fit.npz')
    cache={(r['source'],r['kind']):f for r,f in zip(rows,x)}
    with np.load(training_folder/'additional_features.npz',allow_pickle=False) as f:
        cache.update({(str(n),'shape_preserved_exchange'):v.copy()
                      for n,v in zip(f['shape_sources'],f['shape_features'])})
    with np.load(comparison_folder/'reviewed_features.npz',allow_pickle=False) as f:
        reference_cache={str(n):v.copy() for n,v in zip(f['sources'],f['features'])}
    with np.load(training_folder/f'{review.MODEL}_head.npz',allow_pickle=False) as f:
        head={k:f[k].copy() for k in f.files}
    predictor,encoder=review.Predictor(segmentation),review.ImageFeatures()
    cases={c['path'].name:c for c in comparison.synth.original.load_normal_cases('train')}
    generated_cache={}
    folder=review.ROOT/'outputs/feature_neighbors_v10'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    report=dict(input_comparison=str(comparison_folder.resolve()),cases=[],
        head_sha256=previous['head_sha256'],
        limitations=['One nearest photo per pool, not the previous mean of five distances',
            'Matched89 normal/cross/shape pools; nearest means encoder pair-difference cosine only',
            'Synthetic labels do not establish clinical t(9;22) or breakpoints',
            'No model changes, threshold changes, training, or deployment'])
    for row in previous['results']:
        if row['view']!='both':continue
        source=row['source'];pieces=[]
        saved=next(r for r in result['cases'] if r['source']==source)
        versions={v['id']:v for v in saved['mask_versions']}
        tasks=sorted([t for t in store.catalog.values() if t['source']==source],
                     key=lambda t:(int(t['number']),t['index']))
        if len(tasks)!=4 or set(versions)!={t['id'] for t in tasks}:raise ValueError('Four masks required')
        for task in tasks:
            if review.sha256(task['path'])!=task['source_sha256']:raise ValueError('Source changed')
            version=versions[task['id']]
            if Path(version['mask_file']).name!=version['mask_file']:raise ValueError('Invalid mask name')
            path=store.folder/'records'/task['id']/version['mask_file']
            if review.sha256(path)!=version['mask_sha256']:raise ValueError('Mask version changed')
            with Image.open(path) as image:mask=np.asarray(image)>0
            with Image.open(task['path']) as image:
                gray=np.asarray(image.crop(task['bounds']).convert('L'),dtype=np.float32)
            if gray.shape!=mask.shape:raise ValueError('Mask coordinates changed')
            piece=review.upright_mask(gray,mask)
            if piece is None:raise ValueError('Rotation failed')
            pieces.append(piece)
        side=store.manifest['canvas_sides'][source]
        if any(max(p['gray'].shape)>side for p in pieces):raise ValueError('Would clip input')
        pictures=review.synth.images(pieces,side)
        query=encoder(pictures)
        if not np.allclose(query,reference_cache[source],atol=.002,rtol=.01):
            raise ValueError('Reference feature changed')
        if not np.isclose(review.score(query,head),saved['after'],atol=.02):
            raise ValueError('Reference score changed')
        columns=[dict(title=f'Reviewed reference\n{source}',pictures=pictures,score=review.score(query,head))]
        records=[]
        for pool,kind in [('normal_matched89','original'),('cross_exchange89','cross_exchange'),
                           ('shape_exchange89','shape_preserved_exchange')]:
            neighbor=row['distances'][pool]['neighbors'][0];name=neighbor['source']
            if name not in generated_cache:
                case=cases[name];digest=review.sha256(case['path'])
                if baseline['source_hashes'].get(digest)!={'source':name,'split':'train'}:
                    raise ValueError('Training source changed')
                operations,_=comparison.prepare_case(case,predictor)
                generated,metadata={},{}
                for arm in comparison.ARMS:
                    generated[arm],metadata[arm]=comparison.synth.make_triplet(case,baseline['seed'],prepare_fn=operations[arm])
                if any(generated[a] is None for a in comparison.ARMS):raise ValueError('Paired generation changed')
                side=max(metadata[a]['canvas_side'] for a in comparison.ARMS)
                generated_cache[name]=(variants(generated['learned'],metadata['learned']),side,digest)
            prepared,canvas,digest=generated_cache[name]
            if any(max(p['gray'].shape)>canvas for p in prepared[kind]):raise ValueError('Would clip neighbor')
            images=review.synth.images(prepared[kind],canvas)
            feature=encoder(images)
            if not np.allclose(feature,cache[(name,kind)],atol=.002,rtol=.01):
                raise ValueError(f'Cached neighbor does not reproduce: {name}/{kind}')
            distance=float(np.clip(1-np.dot(query,feature)/(np.linalg.norm(query)*np.linalg.norm(feature)),0,2))
            if not np.isclose(distance,neighbor['distance'],atol=.001):raise ValueError('Nearest distance changed')
            value=review.score(feature,head)
            records.append(dict(pool=pool,kind=kind,source=name,source_sha256=digest,
                                distance=distance,score=value,feature_reproduced=True))
            columns.append(dict(title=f'{kind}\n{name}\ndistance {distance:.3f}',pictures=images,score=value))
        _figure(source,columns,float(head['threshold']),folder)
        report['cases'].append(dict(source=source,reference_score=saved['after'],neighbors=records))
        print(source,':',', '.join(f'{r["kind"]}={r["source"]}' for r in records))
    (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Saved:',folder)
    return report,folder


def _figure(source,columns,threshold,folder):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,4,figsize=(11,10))
    for col,column in enumerate(columns):
        for i,image in enumerate(column['pictures']):
            ax=axes[i,col];ax.imshow(image);ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_color('#e2e8f0')
            if i==0:ax.set_title(column['title']+f'\nE score {column["score"]:.3f}',fontsize=8)
            if col==0:ax.set_ylabel(['chr9 A','chr9 B','chr22 A','chr22 B'][i])
    fig.suptitle(f'{source} | fixed model threshold {threshold:.3f}\nActual model canvases; arbitrary A/B order; synthetic exchange is not clinical truth',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(folder/f'{source}.png',dpi=135);plt.close(fig)


def show(folder,source='CELL_Atlas_CML'):
    from IPython.display import display,Image as DisplayImage
    folder=Path(folder)
    report=json.loads((folder/'report.json').read_text())
    if source not in {r['source'] for r in report['cases']}:raise ValueError('Unknown reference')
    display(DisplayImage(filename=str(folder/f'{source}.png')))
