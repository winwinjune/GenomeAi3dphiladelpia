"""Frozen-model image stress test; transformed images are not biological ground truth."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import compare_segmented_translocation_v3 as comparison
import review_reference_masks_v8 as review
from probe_length_band_v5 import variants

DEFAULT_RESULT=review.DEFAULT_AUDIT/'manual_review_v8/rescore_20261122_025442_283695.json'
STYLES=('baseline','width_085','width_115','contrast_080','contrast_120','resolution_112','resolution_56')
KINDS=('original','sham_rejoin','cross_exchange','shape_preserved_exchange')


def change(pictures,style):
    """Apply the same predefined setting to all four 224px input canvases."""
    result=[]
    for picture in pictures:
        if picture.size!=(224,224):raise ValueError('Expected actual 224px encoder input')
        if style=='baseline':out=picture.copy()
        elif style.startswith('width_'):
            factor={'width_085':.85,'width_115':1.15}[style]
            width=round(224*factor)
            resized=picture.resize((width,224),Image.Resampling.BILINEAR)
            left=(width-224)//2
            if width>224:
                gray=np.asarray(resized.convert('L'))
                if np.any(gray[:,:left]<250) or np.any(gray[:,left+224:]<250):
                    return None  # Never silently clip a chromosome.
            out=Image.new('RGB',(224,224),'white')
            out.paste(resized,((224-width)//2,0))
        elif style.startswith('contrast_'):
            factor={'contrast_080':.8,'contrast_120':1.2}[style]
            pixels=np.asarray(picture,dtype=np.float32)
            out=Image.fromarray(np.clip(255-factor*(255-pixels),0,255).round().astype(np.uint8))
        elif style.startswith('resolution_'):
            size=int(style.split('_')[1])
            out=picture.resize((size,size),Image.Resampling.BILINEAR).resize((224,224),Image.Resampling.BILINEAR)
        else:raise ValueError('Unknown style')
        result.append(out)
    return result


def reviewed_inputs(result_file):
    result=json.loads(Path(result_file).read_text())
    if result['status']!='complete':raise ValueError('Complete review first')
    store=review.ReviewStore(Path(result_file).parent)
    inputs=[]
    for row in result['cases']:
        versions={v['id']:v for v in row['mask_versions']}
        tasks=sorted([t for t in store.catalog.values() if t['source']==row['source']],
                     key=lambda t:(int(t['number']),t['index']))
        if len(tasks)!=4 or set(versions)!={t['id'] for t in tasks}:raise ValueError('Four locked masks required')
        pieces=[]
        for task in tasks:
            if review.sha256(task['path'])!=task['source_sha256']:raise ValueError('Reference changed')
            version=versions[task['id']]
            if Path(version['mask_file']).name!=version['mask_file']:raise ValueError('Invalid mask name')
            path=store.folder/'records'/task['id']/version['mask_file']
            if review.sha256(path)!=version['mask_sha256']:raise ValueError('Locked mask changed')
            with Image.open(path) as image:mask=np.asarray(image)>0
            with Image.open(task['path']) as image:
                gray=np.asarray(image.crop(task['bounds']).convert('L'),dtype=np.float32)
            if mask.shape!=gray.shape:raise ValueError('Mask coordinates changed')
            piece=review.upright_mask(gray,mask)
            if piece is None:raise ValueError('Rotation failed')
            pieces.append(piece)
        side=store.manifest['canvas_sides'][row['source']]
        if any(max(p['gray'].shape)>side for p in pieces):raise ValueError('Would clip reference')
        inputs.append((row,review.synth.images(pieces,side)))
    return result,store,inputs


def run(result_file=DEFAULT_RESULT,limit_sources=None):
    if limit_sources is not None and (type(limit_sources) is not int or limit_sources<1):
        raise ValueError('limit_sources must be positive or None')
    result_file=Path(result_file)
    reviewed,store,references=reviewed_inputs(result_file)
    audit,training_folder,segmentation=review.context(store.manifest['audit_folder'])
    if reviewed['head_sha256']!=audit['head_sha256']:raise ValueError('Reference head mismatch')
    training=json.loads((training_folder/'report.json').read_text())
    expansion=json.loads((Path(training['input_expansion'])/'report.json').read_text())
    baseline=json.loads((Path(expansion['input_comparison'])/'report.json').read_text())
    with np.load(training_folder/f'{review.MODEL}_head.npz',allow_pickle=False) as f:
        head={k:f[k].copy() for k in f.files}
    probe_folder=Path(training['input_probes'])
    with np.load(probe_folder/'features.npz',allow_pickle=False) as f:
        expected={(str(n),str(k)):x.copy() for n,k,x in zip(f['sources'],f['kinds'],f['features'])}
    predictor,encoder=review.Predictor(segmentation),review.ImageFeatures()
    sources=comparison.synth.original.load_normal_cases('validation')
    selected=sources if limit_sources is None else sources[:limit_sources]
    folder=review.ROOT/'outputs/image_style_probe_v11'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    rows,exclusions,previews,stored_features=[],[],[],[]
    threshold=float(head['threshold'])

    def evaluate(source,cohort,kind,images,expected_score=None,expected_feature=None,mask_review=None):
        pictures=[encoder.transform.transforms[0](im) for im in images]
        base_feature=encoder(pictures)
        base_score=review.score(base_feature,head)
        if expected_feature is not None and not np.allclose(base_feature,expected_feature,atol=.002,rtol=.01):
            raise ValueError(f'Baseline feature changed: {source}/{kind}')
        if expected_score is not None and not np.isclose(base_score,expected_score,atol=.02):
            raise ValueError('Reviewed baseline score changed')
        for style in STYLES:
            transformed=change(pictures,style)
            if transformed is None:
                exclusions.append(dict(source=source,cohort=cohort,kind=kind,style=style,reason='would_clip_foreground'))
                continue
            feature=base_feature if style=='baseline' else encoder(transformed)
            value=review.score(feature,head)
            rows.append(dict(source=source,cohort=cohort,kind=kind,style=style,score=value,
                delta=value-base_score,flagged=value>threshold,baseline_flagged=base_score>threshold,
                flipped=(value>threshold)!=(base_score>threshold),mask_review_needed=mask_review))
            stored_features.append(feature)
        if len(previews)<2 and cohort=='validation' and kind in ('original','cross_exchange'):
            previews.append((source,kind,pictures))

    for case in tqdm(selected,desc='Fixed validation image-style probes'):
        name=case['path'].name
        digest=review.sha256(case['path'])
        if baseline['source_hashes'].get(digest)!={'source':name,'split':'validation'}:
            raise ValueError('Validation source changed')
        operations,records=comparison.prepare_case(case,predictor)
        generated,metadata={},{}
        for arm in comparison.ARMS:
            generated[arm],metadata[arm]=comparison.synth.make_triplet(case,baseline['seed'],prepare_fn=operations[arm])
        if generated['learned'] is None:
            exclusions.append(dict(source=name,reason='learned_preparation_failed'));continue
        transformed=variants(generated['learned'],metadata['learned'])
        side=max(metadata[a]['canvas_side'] for a in comparison.ARMS if generated[a] is not None)
        for kind in KINDS:
            if any(max(p['gray'].shape)>side for p in transformed[kind]):raise ValueError('Would clip initial canvas')
            evaluate(name,'validation',kind,review.synth.images(transformed[kind],side),
                     expected_feature=expected[(name,kind)],
                     mask_review=any(r['review_flags'] for r in records['learned']))
    for row,pictures in references:
        evaluate(row['source'],'reviewed_reference','reviewed',pictures,expected_score=row['after'])
    summaries={}
    for cohort,kinds in [('validation',KINDS),('reviewed_reference',('reviewed',))]:
        summaries[cohort]={}
        for kind in kinds:
            summaries[cohort][kind]={}
            for style in STYLES:
                subset=[r for r in rows if (r['cohort'],r['kind'],r['style'])==(cohort,kind,style)]
                summaries[cohort][kind][style]=dict(count=len(subset),flagged=sum(r['flagged'] for r in subset),
                    flips=sum(r['flipped'] for r in subset),
                    new_flags=sum(r['flagged'] and not r['baseline_flagged'] for r in subset),
                    removed_flags=sum(not r['flagged'] and r['baseline_flagged'] for r in subset),
                    median_delta=float(np.median([r['delta'] for r in subset])) if subset else None,
                    median_abs_delta=float(np.median([abs(r['delta']) for r in subset])) if subset else None)
    report=dict(purpose='fixed_model_image_style_stress_test',limit_sources=limit_sources,
        input_review_result=str(result_file.resolve()),review_sha256=review.sha256(result_file),
        head_sha256=audit['head_sha256'],encoder_sha256=training['encoder_checkpoint_sha256'],
        segmentation_sha256=training['segmentation_checkpoint_sha256'],threshold=threshold,
        attempted_validation_sources=len(selected),styles=list(STYLES),results=rows,summary=summaries,exclusions=exclusions,
        limitations=['Width scaling also changes apparent band spacing and is not biological ground truth',
            'Contrast may clip dark intensities; downsampling loses band detail; these are stress interventions',
            'Same setting applied to all four crops and all synthetic/control kinds; no segmentation rerun after intervention',
            'Transforms are applied after the original resize to 224, before normalization',
            'Validation37 and reviewed3 are reused development data, not independent performance evidence',
            'Ground-truth boxes used; mask-review flags retained; not end-to-end detection evaluation',
            'No fitting, threshold tuning, best-style selection, diagnosis, or deployment'])
    (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(folder/'features.npz',features=np.asarray(stored_features),
        sources=np.asarray([r['source'] for r in rows]),kinds=np.asarray([r['kind'] for r in rows]),
        styles=np.asarray([r['style'] for r in rows]),cohorts=np.asarray([r['cohort'] for r in rows]))
    _preview(previews,folder)
    for style in STYLES:
        print(style,{k:f'{summaries["validation"][k][style]["flips"]}/{summaries["validation"][k][style]["count"]} flipped'
                     for k in KINDS})
    print('Reference scores:',{n:{r['style']:round(r['score'],3) for r in rows if r['source']==n and r['cohort']=='reviewed_reference'}
                               for n in [r['source'] for r,_ in references]})
    print('Saved:',folder)
    return report,folder


def _preview(previews,folder):
    if not previews:
        return
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(previews)*4,len(STYLES),figsize=(15,12),squeeze=False)
    for j,(source,kind,pictures) in enumerate(previews):
        for col,style in enumerate(STYLES):
            changed=change(pictures,style)
            for i in range(4):
                ax=axes[j*4+i,col];ax.axis('off')
                if changed is not None:ax.imshow(changed[i])
                else:ax.text(.1,.5,'Skipped: clipping',fontsize=7)
                if i==0:ax.set_title(f'{style}\n{source}\n{kind}',fontsize=7)
    fig.suptitle('Identical settings across original and synthetic inputs; not clinical labels')
    fig.tight_layout();fig.savefig(folder/'preview.png',dpi=110);plt.close(fig)


def show(folder):
    from IPython.display import display,Image as DisplayImage
    display(DisplayImage(filename=str(Path(folder)/'preview.png')))
