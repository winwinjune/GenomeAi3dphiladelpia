"""Review four masks of a single catalogue-normal source, then freeze-score E/F."""
import importlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import review_reference_masks_v8 as review
from inspect_source_control_v14 import SOURCE_FOLDER,EXPECTED_SHA

F_FOLDER=review.ROOT/'outputs/style_training_v12/20261122_155730_471528'
F_NAME='F_style_augmented_fit_same_calibration'
DEFAULT_FOLDER=SOURCE_FOLDER/'mask_review_v15'


def prepare():
    crop_file=SOURCE_FOLDER/'crop_preview_v14/manifest.json'
    crops=json.loads(crop_file.read_text())
    if crops['source_sha256']!=EXPECTED_SHA or review.sha256(crops['source_path'])!=EXPECTED_SHA:
        raise ValueError('Source image changed')
    audit,training_folder,segmentation=review.context(review.DEFAULT_AUDIT)
    f_report=json.loads((F_FOLDER/'report.json').read_text())
    if f_report['limit_training_sources'] is not None or f_report['augmented_sources']!=473:
        raise ValueError('Use full F training result')
    if Path(f_report['input_training']).resolve()!=training_folder.resolve():raise ValueError('F baseline differs')
    f_sha=review.sha256(F_FOLDER/f'{F_NAME}_head.npz')
    folder=DEFAULT_FOLDER
    manifest_file=folder/'manifest.json'
    if manifest_file.exists():
        manifest=json.loads(manifest_file.read_text())
        if manifest['input_crops_sha256']!=review.sha256(crop_file) or manifest['f_head_sha256']!=f_sha:
            raise ValueError('Crop coordinates or F head changed after preparation')
        print('기존 정상 대조 검토 폴더:',folder)
        return folder
    predictor=review.Predictor(segmentation)
    with Image.open(crops['source_path']) as image:photo=image.convert('RGB')
    folder.mkdir(parents=True,exist_ok=True)
    tasks=[];visuals=[];dimensions=[]
    expected={(n,i) for n in ('9','22') for i in range(2)}
    actual={(r['chromosome'].removeprefix('chr'),r['index']) for r in crops['rows']}
    if actual!=expected or len(crops['rows'])!=4:raise ValueError('Four distinct crops required')
    for row in sorted(crops['rows'],key=lambda r:(int(r['chromosome'][3:]),r['index'])):
        number=row['chromosome'][3:];index=row['index'];box=row['box_xyxy']
        prediction=predictor.predict(photo,box)
        task_id=f'normal_control_chr{number}_{index}'
        draft_file=task_id+'_draft.png'
        Image.fromarray(prediction['selected'].astype(np.uint8)*255).save(folder/draft_file)
        task=dict(id=task_id,source=crops['source_id'],path=crops['source_path'],source_sha256=EXPECTED_SHA,
            split='reference_exploration',cohort='normal_catalogue_control_do_not_train',number=number,
            index=index,box=box,bounds=list(prediction['old']['bounds']),draft_file=draft_file)
        tasks.append(task);visuals.append((task,prediction))
        dimensions.append(max(box[2]-box[0],box[3]-box[1]))
        piece=review.upright_mask(prediction['old']['gray'],prediction['selected'])
        if piece is not None:dimensions.append(max(piece['gray'].shape))
    manifest=dict(audit_folder=str(review.DEFAULT_AUDIT),head_sha256=audit['head_sha256'],
        f_folder=str(F_FOLDER),f_head_sha256=f_sha,input_crops_sha256=review.sha256(crop_file),
        canvas_sides={crops['source_id']:int(max(dimensions)+12)},tasks=tasks,
        purpose='One catalogue-normal source; reviewed exploratory E/F scoring only')
    manifest_file.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    _preview(visuals,folder)
    print('정상 대조 마스크 초안4개 준비:',folder)
    print('초안은 정답이 아닙니다. 네 마스크 검토 저장 전 채점하지 않습니다.')
    return folder


def _preview(visuals,folder,title=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(4,3,figsize=(10,12))
    for i,(task,prediction) in enumerate(visuals):
        gray=prediction['old']['gray'];mask=prediction['selected']
        left,top=task['bounds'][:2];x1,y1,x2,y2=task['box']
        axes[i,0].imshow(gray,cmap='gray',vmin=0,vmax=255)
        axes[i,0].add_patch(Rectangle((x1-left,y1-top),x2-x1,y2-y1,fill=False,color='orange'))
        axes[i,1].imshow(gray,cmap='gray',vmin=0,vmax=255)
        if mask.any():axes[i,1].contour(mask,[.5],colors=['#22c55e'])
        axes[i,2].imshow(np.where(mask,gray,255),cmap='gray',vmin=0,vmax=255)
        axes[i,0].set_title(f'chr{task["number"]} #{task["index"]+1} | original')
        axes[i,1].set_title('Model-mask draft');axes[i,2].set_title('Selected source pixels')
        for ax in axes[i]:ax.axis('off')
    fig.suptitle(title or 'Catalogue-normal source | inspect chromosome boundary vs cutout outline\nDraft masks, no scores or training')
    fig.tight_layout();fig.savefig(folder/'draft_preview.png',dpi=120);plt.close(fig)


def show(folder=DEFAULT_FOLDER):
    from IPython.display import display,Image as DisplayImage
    display(DisplayImage(filename=str(Path(folder)/'draft_preview.png')))


def launch(folder=DEFAULT_FOLDER):
    server=review._server
    importlib.reload(review)
    review._server=server
    return review.launch(folder)


def score(folder=DEFAULT_FOLDER):
    folder=Path(folder);store=review.ReviewStore(folder);manifest=store.manifest
    audit,training_folder,_=review.context(manifest['audit_folder'])
    if audit['head_sha256']!=manifest['head_sha256']:raise ValueError('E head changed')
    f_folder=Path(manifest['f_folder'])
    if review.sha256(f_folder/f'{F_NAME}_head.npz')!=manifest['f_head_sha256']:raise ValueError('F head changed')
    pending=[t for t in store.tasks()['tasks'] if t['status']!='reviewed']
    if pending:
        print(f'검토 저장 필요: {len(pending)}/4개. 판단 어려움은 보류합니다.')
        for task in pending:print(f'chr{task["number"]} #{task["index"]+1}: {task["status"]}')
        return dict(status='needs_review',pending=pending),None
    pieces=[];versions=[]
    tasks=sorted(store.catalog.values(),key=lambda t:(int(t['number']),t['index']))
    if len(tasks)!=4:raise ValueError('Four masks required')
    for task in tasks:
        store.item(task['id'])
        record=store.storage._latest(task['id'])
        mask_path=folder/'records'/task['id']/record['mask_file']
        with Image.open(mask_path) as image:mask=np.asarray(image)>0
        with Image.open(task['path']) as image:gray=np.asarray(image.crop(task['bounds']).convert('L'),dtype=np.float32)
        if mask.shape!=gray.shape:raise ValueError('Mask coordinates changed')
        piece=review.upright_mask(gray,mask)
        if piece is None:raise ValueError('Cannot rotate reviewed mask')
        pieces.append(piece)
        versions.append(dict(id=task['id'],mask_file=record['mask_file'],sha256=review.sha256(mask_path)))
    source=tasks[0]['source'];side=manifest['canvas_sides'][source]
    if any(max(p['gray'].shape)>side for p in pieces):raise ValueError('Corrected mask exceeds fixed canvas; review required')
    feature=review.ImageFeatures()(review.synth.images(pieces,side))
    rows=[]
    for name,path in [(review.MODEL,training_folder/f'{review.MODEL}_head.npz'),(F_NAME,f_folder/f'{F_NAME}_head.npz')]:
        with np.load(path,allow_pickle=False) as f:head={k:f[k].copy() for k in f.files}
        value=review.score(feature,head);threshold=float(head['threshold'])
        rows.append(dict(model=name,head_sha256=review.sha256(path),score=value,threshold=threshold,exceeds_threshold=value>threshold))
        print(f'{name}: 점수 {value:.3f} | 기준 {threshold:.3f} | 기준 초과 {value>threshold}')
    report=dict(status='complete',source=source,source_sha256=EXPECTED_SHA,canvas_side=side,mask_versions=versions,
        results=rows,limitations=['Single catalogue-normal image; source acquisition conditions and patient independence unknown',
                                 'Reviewed mask status does not establish pixel accuracy or molecular negativity',
                                 'Exploratory scores only, no training, calibration changes, diagnosis, or deployment'])
    path=folder/('scores_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print('정상 대조 탐색 결과:',path)
    return report,path
