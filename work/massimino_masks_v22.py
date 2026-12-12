"""Review published case masks; compare frozen heads at three timepoints of one case."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import preview_massimino_v21 as preview
import normal_control_masks_v15 as controls
from normal_control_masks_v15 import review,F_FOLDER,F_NAME

FOLDER=preview.SOURCE/'mask_review_v22'
CROPS=preview.FOLDER/'crop_manifest.json'
PLAN=preview.SOURCE/'fixed_model_plan.json'

def validate_plan():
    plan=json.loads(PLAN.read_text(encoding='utf8'))
    if review.sha256(preview.SOURCE/'evidence_registry.json')!=plan['evidence_registry_sha256']:
        raise ValueError('Evidence registry changed')
    for name,head in plan['heads'].items():
        if review.sha256(head['path'])!=head['sha256']:
            raise ValueError('Pre-registered head changed: '+name)
        with np.load(head['path'],allow_pickle=False) as data:
            if float(data['threshold'])!=head['threshold']:
                raise ValueError('Pre-registered threshold changed')
    return plan



def prepare():
    crops=json.loads(CROPS.read_text())
    plan=validate_plan()
    if crops['fixed_model_plan_sha256']!=review.sha256(PLAN):
        raise ValueError('Fixed model plan changed')
    panels={r['panel_id']:dict(case_group_id=r['case_group_id'],published_panel_label=r['source_panel_label'],panel=r['timepoint']) for r in crops['rows']}
    audit,training_folder,segmentation=review.context(review.DEFAULT_AUDIT)
    f_report=json.loads((F_FOLDER/'report.json').read_text())
    if f_report['limit_training_sources'] is not None or f_report['augmented_sources']!=473:
        raise ValueError('Use the full F training result')
    if Path(f_report['input_training']).resolve()!=training_folder.resolve():raise ValueError('F baseline mismatch')
    f_sha=review.sha256(F_FOLDER/f'{F_NAME}_head.npz')
    if audit['head_sha256']!=plan['heads'][review.MODEL]['sha256'] or f_sha!=plan['heads'][F_NAME]['sha256']:
        raise ValueError('Review models differ from pre-registered models')
    manifest_file=FOLDER/'manifest.json'
    if manifest_file.exists():
        old=json.loads(manifest_file.read_text())
        if old['input_crops_sha256']!=review.sha256(CROPS) or old['f_head_sha256']!=f_sha:
            raise ValueError('Prepared input coordinates or model changed')
        print('기존 논문 마스크 검토:',FOLDER)
        return FOLDER
    groups={}
    for row in crops['rows']:groups.setdefault(row['panel_id'],[]).append(row)
    if set(groups)!={'Massimino_2019_'+timepoint for timepoint in preview.CONFIG}:raise ValueError('Expected three published timepoints')
    if {r['case_group_id'] for r in crops['rows']}!={plan['case_group_id']}:raise ValueError('Case grouping changed')
    predictor=review.Predictor(segmentation)
    FOLDER.mkdir(parents=True,exist_ok=True)
    tasks=[];sides={};source_info={}
    for source,rows in groups.items():
        if len(rows)!=4 or {(r['chromosome'],r['index']) for r in rows}!={(n,i) for n in ('chr9','chr22') for i in range(2)}:
            raise ValueError('Four distinct chromosome crops required')
        path=Path(rows[0]['source_path']);digest=review.sha256(path)
        if any(r['source_sha256']!=digest for r in rows):raise ValueError('Figure image changed')
        with Image.open(path) as image:photo=image.convert('RGB')
        visuals=[];extents=[]
        for row in sorted(rows,key=lambda r:(int(r['chromosome'][3:]),r['index'])):
            box=row['box_xyxy_original'];number=row['chromosome'][3:];index=row['index']
            pl,pt,pr,pb=row['panel_box_original'];x1,y1,x2,y2=box
            if not(pl<=x1<x2<=pr and pt<=y1<y2<=pb):raise ValueError('Target outside G-band panel')
            predicted=predictor.predict(photo,box)
            l,t,r,b=predicted['old']['bounds']
            if not(pl<=l<r<=pr and pt<=t<b<=pb):
                raise ValueError('Context would include another figure panel')
            task_id=f'{source}_chr{number}_{index}'
            draft_file=task_id+'_draft.png'
            Image.fromarray(predicted['selected'].astype(np.uint8)*255).save(FOLDER/draft_file)
            task=dict(id=task_id,source=source,path=str(path),source_sha256=digest,
                split='reference_exploration',cohort='published_case_do_not_train',
                number=number,index=index,box=box,bounds=list(predicted['old']['bounds']),draft_file=draft_file)
            tasks.append(task);visuals.append((task,predicted));extents.append(max(x2-x1,y2-y1))
        # Frame fixed by source coordinates, never expanded to favor a score.
        sides[source]=int(max(extents)+12)
        source_info[source]=dict(case_group_id=panels[source]['case_group_id'],
            published_panel_label=panels[source]['published_panel_label'],panel=panels[source]['panel'],
            source_sha256=digest,pixel_annotation='project draft, separate from author-reported label')
        preview_folder=FOLDER/source;preview_folder.mkdir(exist_ok=True)
        controls._preview(visuals,preview_folder,title=f'{source} | author panel label {panels[source]["published_panel_label"]}\nDraft masks; no scores or training')
    manifest=dict(audit_folder=str(review.DEFAULT_AUDIT),head_sha256=audit['head_sha256'],
        f_folder=str(F_FOLDER),f_head_sha256=f_sha,input_crops_sha256=review.sha256(CROPS),
        canvas_sides=sides,tasks=tasks,panel_evidence=source_info,
        fixed_model_plan_sha256=review.sha256(PLAN),purpose='Three G-band timepoints from one case; mask review only; no training')
    manifest_file.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('논문 마스크 초안12개 준비:',FOLDER)
    print('진단=전좌 / 2017·2019=정상 추적 · 같은 환자 그룹 · 검토 전 채점 없음')
    return FOLDER


def launch(folder=FOLDER):
    return controls.launch(folder)


def show(folder=FOLDER):
    from IPython.display import display,Image as DisplayImage
    for source in ('Massimino_2019_'+t for t in preview.CONFIG):
        print(source)
        display(DisplayImage(filename=str(Path(folder)/source/'draft_preview.png')))


def score(folder=FOLDER):
    validate_plan()
    folder=Path(folder);store=review.ReviewStore(folder);manifest=store.manifest
    if review.sha256(PLAN)!=manifest['fixed_model_plan_sha256']:
        raise ValueError('Fixed model plan changed')
    if review.sha256(CROPS)!=manifest['input_crops_sha256']:raise ValueError('Crop coordinates changed')
    audit,training_folder,_=review.context(manifest['audit_folder'])
    if audit['head_sha256']!=manifest['head_sha256']:raise ValueError('E head changed')
    f_folder=Path(manifest['f_folder'])
    if review.sha256(f_folder/f'{F_NAME}_head.npz')!=manifest['f_head_sha256']:raise ValueError('F head changed')
    pending=[r for r in store.tasks()['tasks'] if r['status']!='reviewed']
    if pending:
        print(f'검토 저장 필요: {len(pending)}/{len(store.catalog)}개. 판단 어려움은 보류합니다.')
        for row in pending:print(row['source'],f'chr{row["number"]} #{row["index"]+1}',row['status'])
        return dict(status='needs_review',pending=pending),None
    heads={}
    for name,path in [(review.MODEL,training_folder/f'{review.MODEL}_head.npz'),(F_NAME,f_folder/f'{F_NAME}_head.npz')]:
        with np.load(path,allow_pickle=False) as f:heads[name]={k:f[k].copy() for k in f.files}
    encoder=review.ImageFeatures();results=[];features=[];sources=[]
    for source,info in manifest['panel_evidence'].items():
        tasks=sorted([t for t in store.catalog.values() if t['source']==source],key=lambda t:(int(t['number']),t['index']))
        if len(tasks)!=4:raise ValueError('Four masks per panel required')
        pieces=[];versions=[]
        for task in tasks:
            store.item(task['id'])
            record=store.storage._latest(task['id'])
            path=folder/'records'/task['id']/record['mask_file']
            with Image.open(path) as image:mask=np.asarray(image)>0
            with Image.open(task['path']) as image:gray=np.asarray(image.crop(task['bounds']).convert('L'),dtype=np.float32)
            if mask.shape!=gray.shape:raise ValueError('Mask coordinates changed')
            piece=review.upright_mask(gray,mask)
            if piece is None:raise ValueError('Reviewed mask cannot be rotated')
            pieces.append(piece);versions.append(dict(id=task['id'],mask_file=record['mask_file'],sha256=review.sha256(path)))
        side=manifest['canvas_sides'][source]
        if any(max(p['gray'].shape)>side for p in pieces):raise ValueError('Corrected mask exceeds fixed frame; review required')
        feature=encoder(review.synth.images(pieces,side));features.append(feature);sources.append(source)
        for name,head in heads.items():
            value=review.score(feature,head);threshold=float(head['threshold'])
            results.append(dict(source=source,case_group_id=info['case_group_id'],
                published_panel_label=info['published_panel_label'],model=name,score=value,
                threshold=threshold,exceeds_threshold=value>threshold,mask_versions=versions,
                canvas_side=side,source_sha256=info['source_sha256']))
            print(f'{source} | 논문 라벨 {info["published_panel_label"]} | {name}: {value:.3f} / 기준 {threshold:.3f} | 기준 초과 {value>threshold}')
    output=folder/('scores_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    report=dict(status='complete',results=results,case_groups=1,
        head_sha256={review.MODEL:manifest['head_sha256'],F_NAME:manifest['f_head_sha256']},
        input_crops_sha256=manifest['input_crops_sha256'],
        fixed_model_plan_sha256=manifest['fixed_model_plan_sha256'],
        limitations=['Three timepoints from one case, not a diagnostic accuracy estimate',
            'Author-reported panel labels and project masks are separate provenance layers',
            'Published figures have different scales and limited detail; no breakpoint pixel labels',
            'No training, threshold adjustment, independent testing claim, or deployment'])
    output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(output.with_suffix('.npz'),features=np.asarray(features),sources=np.asarray(sources))
    print('논문 사례 탐색 비교 저장:',output.with_suffix('.json'))
    return report,output.with_suffix('.json')
