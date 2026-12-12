"""Review three legacy reference sources in an isolated, nontraining store."""
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import normal_control_masks_v15 as controls
from normal_control_masks_v15 import review,F_FOLDER,F_NAME
import aggregate_real_evidence_v26 as aggregate

FOLDER=review.ROOT/'outputs/remaining_reference_review_v27'
CROPS=FOLDER/'input_sources.json'
PLAN=FOLDER/'fixed_model_plan.json'
SOURCES=('T922_CML','Vinhas_2018_patient','Wellcome')


def validate_plan():
    plan=json.loads(PLAN.read_text(encoding='utf8'))
    if review.sha256(CROPS)!=plan['input_sources_sha256']:
        raise ValueError('Input sources changed')
    for name,head in plan['heads'].items():
        if review.sha256(head['path'])!=head['sha256']:
            raise ValueError('Fixed head changed')
        with np.load(head['path'],allow_pickle=False) as data:
            if float(data['threshold'])!=head['threshold']:
                raise ValueError('Fixed threshold changed')
    for row in json.loads(CROPS.read_text(encoding='utf8'))['rows']:
        if review.sha256(row['source_path'])!=row['source_sha256']:
            raise ValueError('Source image changed')
    return plan


def prepare():
    cases=review.reference_cases()
    audit,training,segmentation=review.context(review.DEFAULT_AUDIT)
    old_plan=json.loads((review.ROOT/aggregate.PLAN).read_text(encoding='utf8'))
    comparison=json.loads((aggregate.FOLDER/'comparison.json').read_text(encoding='utf8'))
    selected={r['source']:r for r in comparison['rows'] if r['source'] in SOURCES}
    if set(selected)!=set(SOURCES):raise ValueError('Missing source rows')
    rows=[]
    for source in SOURCES:
        case=cases[source]
        rows.append(dict(source=source,source_path=str(case['path']),
            source_sha256=review.sha256(case['path']),boxes=case['boxes'],
            group_id=selected[source]['group_id'],
            label_provenance=selected[source]['label_provenance'],
            previous_automask_E=selected[source]['models'][review.MODEL]))
    manifest_file=FOLDER/'manifest.json'
    if manifest_file.exists():
        validate_plan()
        if json.loads(CROPS.read_text(encoding='utf8'))['rows']!=rows:
            raise ValueError('Source coordinates or prior result changed')
        print('기존 검토 폴더:',FOLDER)
        return FOLDER
    FOLDER.mkdir(parents=True,exist_ok=True)
    CROPS.write_text(json.dumps(dict(rows=rows,training_target=None),indent=2),encoding='utf8')
    plan=dict(heads=old_plan['heads'],input_sources_sha256=review.sha256(CROPS),
        purpose='Three reused reference sources; fixed E/F, no training',
        source_plan_sha256=review.sha256(review.ROOT/aggregate.PLAN))
    PLAN.write_text(json.dumps(plan,indent=2),encoding='utf8')
    validate_plan()
    if audit['head_sha256']!=plan['heads'][review.MODEL]['sha256']:
        raise ValueError('Baseline identity mismatch')
    predictor=review.Predictor(segmentation)
    tasks=[];sides={};info={}
    for row in rows:
        source=row['source'];case=cases[source]
        # Preserve the original reference framing policy before manual review.
        operations,_=review.prepare_case(case,predictor)
        pieces=[]
        for arm in ('heuristic','learned'):
            for number in ('9','22'):
                for box in case['boxes'][number]:
                    piece,reason=operations[arm](None,box)
                    if reason or piece is None:raise ValueError(f'Prior frame unavailable: {source}, {reason}')
                    pieces.append(piece)
        sides[source]=max(max(p['gray'].shape) for p in pieces)+12
        with Image.open(case['path']) as image:photo=image.convert('RGB')
        visuals=[]
        for number in ('9','22'):
            for index,box in enumerate(case['boxes'][number]):
                predicted=predictor.predict(photo,box)
                task_id=f'{source}_chr{number}_{index}';draft=task_id+'_draft.png'
                Image.fromarray(predicted['selected'].astype(np.uint8)*255).save(FOLDER/draft)
                task=dict(id=task_id,source=source,path=str(case['path']),
                    source_sha256=row['source_sha256'],split='reference_exploration',
                    cohort='legacy_reference_do_not_train',number=number,index=index,
                    box=list(box),bounds=list(predicted['old']['bounds']),draft_file=draft)
                tasks.append(task);visuals.append((task,predicted))
        target=FOLDER/source;target.mkdir(exist_ok=True)
        controls._preview(visuals,target,title=f'{source} | legacy positive reference\nUnapproved draft masks; no scores or training')
        info[source]=dict(case_group_id=row['group_id'],published_panel_label=1,
            label_provenance=row['label_provenance'],source_sha256=row['source_sha256'],
            previous_automask_E=row['previous_automask_E'])
    manifest=dict(audit_folder=str(review.DEFAULT_AUDIT),head_sha256=audit['head_sha256'],
        f_folder=str(F_FOLDER),f_head_sha256=plan['heads'][F_NAME]['sha256'],
        input_crops_sha256=review.sha256(CROPS),fixed_model_plan_sha256=review.sha256(PLAN),
        canvas_sides=sides,tasks=tasks,panel_evidence=info,
        purpose='Separate source groups; existing label provenance retained; never training')
    manifest_file.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('세 출처 마스크 초안12개 준비:',FOLDER)
    print('기존 점수 보존 · 검토 저장 전 재채점 보류 · 학습 없음')
    return FOLDER


def launch(folder=FOLDER):
    return controls.launch(folder)


def show(folder=FOLDER):
    from IPython.display import Image as DisplayImage,display
    for source in SOURCES:
        print(source)
        display(DisplayImage(filename=str(Path(folder)/source/'draft_preview.png')))


def frame_audit(folder=FOLDER):
    """Inspect geometry without an encoder or scores; preserve the original manifest."""
    folder=Path(folder);store=review.ReviewStore(folder)
    rows=[]
    for source in store.manifest['panel_evidence']:
        tasks=[t for t in store.catalog.values() if t['source']==source]
        maximum=0;pending=[]
        for task in tasks:
            store.item(task['id'])
            record=store.storage._latest(task['id'])
            if not record or record['status']!='reviewed':
                pending.append(task['id']);continue
            with Image.open(folder/'records'/task['id']/record['mask_file']) as im:mask=np.asarray(im)>0
            with Image.open(task['path']) as im:gray=np.asarray(im.crop(task['bounds']).convert('L'),dtype=np.float32)
            piece=review.upright_mask(gray,mask)
            if piece is None:raise ValueError('Reviewed mask cannot be rotated')
            maximum=max(maximum,max(piece['gray'].shape))
        original=int(store.manifest['canvas_sides'][source])
        alternative=max(original,math.ceil(max(math.hypot(t['box'][2]-t['box'][0],t['box'][3]-t['box'][1]) for t in tasks))+12)
        rows.append(dict(source=source,original_canvas_side=original,
            reviewed_max_extent=maximum,original_frame_overflow=maximum>original,
            alternative_canvas_side=alternative,alternative_fits=maximum<=alternative,pending=pending))
    return rows


def framing_plan(folder):
    """Freeze a score-independent fallback rule, never choose a frame by model response."""
    folder=Path(folder);store=review.ReviewStore(folder)
    policy=dict(policy='bbox_diagonal_bound_v28',margin_pixels=12,
        rule='For overflow sensitivity only: max(original side, ceil(max original target-box diagonal)+12)',
        original_review_manifest_sha256=review.sha256(folder/'manifest.json'),
        fixed_model_plan_sha256=review.sha256(PLAN),
        alternative_sides={source:max(int(store.manifest['canvas_sides'][source]),
            math.ceil(max(math.hypot(t['box'][2]-t['box'][0],t['box'][3]-t['box'][1])
                for t in store.catalog.values() if t['source']==source))+12)
            for source in store.manifest['panel_evidence']},
        limitation='Changed framing is a separate exploratory input; not directly comparable to historical framing')
    path=folder/'framing_policy_v28.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf8'))!=policy:raise ValueError('Framing policy changed')
    else:path.write_text(json.dumps(policy,indent=2),encoding='utf8')
    return policy,path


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
    policy,policy_file=framing_plan(folder)
    encoder=review.ImageFeatures();results=[];features=[];sources=[]
    sensitivity_results=[];sensitivity_features=[];sensitivity_sources=[];review_cases=[]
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
        original_side=int(manifest['canvas_sides'][source]);side=original_side
        extent=max(max(p['gray'].shape) for p in pieces)
        overflow=extent>original_side
        if overflow:
            side=policy['alternative_sides'][source]
            review_cases.append(dict(source=source,status='original_frame_overflow',
                original_canvas_side=original_side,reviewed_max_extent=extent,
                alternative_canvas_side=side,mask_versions=versions))
            if extent>side:
                print(f'{source} | 마스크 범위 검토 필요: {extent}px > {side}px')
                continue
            print(f'{source} | 기존 화면 {original_side}px 초과({extent}px) → 별도 탐색 화면 {side}px')
        feature=encoder(review.synth.images(pieces,side))
        if overflow:
            sensitivity_features.append(feature);sensitivity_sources.append(source)
        else:features.append(feature);sources.append(source)
        for name,head in heads.items():
            value=review.score(feature,head);threshold=float(head['threshold'])
            target=sensitivity_results if overflow else results
            target.append(dict(source=source,case_group_id=info['case_group_id'],
                published_panel_label=info['published_panel_label'],label_provenance=info['label_provenance'],
                previous_automask_E=info['previous_automask_E'],model=name,score=value,
                threshold=threshold,exceeds_threshold=value>threshold,mask_versions=versions,
                canvas_side=side,original_canvas_side=original_side,
                framing_policy=policy['policy'] if overflow else 'original_fixed_canvas',
                historical_frame_comparable=not overflow,source_sha256=info['source_sha256']))
            tag='화면 변경 탐색' if overflow else '기존 화면'
            print(f'{source} | {tag} | 출처 라벨 {info["published_panel_label"]} | {name}: {value:.3f} / 기준 {threshold:.3f} | 기준 초과 {value>threshold}')
    output=folder/('scores_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    report=dict(status='complete_with_frame_review' if review_cases else 'complete',
        results=results,sensitivity_results=sensitivity_results,review_cases=review_cases,
        framing_policy_sha256=review.sha256(policy_file),
        case_groups=None,source_groups=len(manifest['panel_evidence']),
        head_sha256={review.MODEL:manifest['head_sha256'],F_NAME:manifest['f_head_sha256']},
        input_crops_sha256=manifest['input_crops_sha256'],
        fixed_model_plan_sha256=manifest['fixed_model_plan_sha256'],
        limitations=['Three reused reference sources, patient independence not established',
            'Legacy source label provenance retained; not all sources reaudited as author-level labels',
            'Published figures have different scales and limited detail; no breakpoint pixel labels',
            'Overflow sensitivity uses a changed geometric canvas and must not replace the original-frame result silently',
            'No training, threshold adjustment, independent testing claim, or deployment'])
    output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(output.with_suffix('.npz'),features=np.asarray(features,dtype=np.float32).reshape(-1,2048),
        sources=np.asarray(sources,dtype=str),
        sensitivity_features=np.asarray(sensitivity_features,dtype=np.float32).reshape(-1,2048),
        sensitivity_sources=np.asarray(sensitivity_sources,dtype=str))
    print('참고사례 검토 후 비교 저장:',output.with_suffix('.json'))
    return report,output.with_suffix('.json')
