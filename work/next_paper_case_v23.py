"""Acquire a prespecified new case for fixed-head exploration; no automatic scoring."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request,urlopen

import numpy as np
from PIL import Image

from normal_control_masks_v15 import review,F_FOLDER,F_NAME

FOLDER=review.ROOT/'outputs/paper_evidence_v23'


def plan():
    source_file=FOLDER/'evidence_registry.json'
    evidence=json.loads(source_file.read_text(encoding='utf8'))
    audit,training_folder,_=review.context(review.DEFAULT_AUDIT)
    heads={}
    for name,path in [(review.MODEL,training_folder/f'{review.MODEL}_head.npz'),(F_NAME,F_FOLDER/f'{F_NAME}_head.npz')]:
        with np.load(path,allow_pickle=False) as f:threshold=float(f['threshold'])
        heads[name]=dict(path=str(path),sha256=review.sha256(path),threshold=threshold)
    if heads[review.MODEL]['sha256']!=audit['head_sha256']:raise ValueError('E identity changed')
    full_f=json.loads((F_FOLDER/'report.json').read_text())
    if full_f['limit_training_sources'] is not None or full_f['augmented_sources']!=473:
        raise ValueError('Use the full F model')
    registry_sha=hashlib.sha256(source_file.read_bytes()).hexdigest()
    path=FOLDER/'fixed_model_plan.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['heads']!=heads or saved['evidence_registry_sha256']!=registry_sha:
            raise ValueError('Prespecified case or fixed models changed')
        return saved,FOLDER
    result=dict(case_group_id=evidence['article']['case_group_id'],heads=heads,
        evidence_registry_sha256=registry_sha,selection=evidence['selection'],
        procedure=['Inspect original composite and isolate G-band panel',
                   'Review two chr9 and two chr22 crops and masks within each source panel',
                   'Apply the recorded E/F models and thresholds without tuning'],
        training_started=False,automatic_score=False,
        limitations=evidence['limitations'])
    path.write_text(json.dumps(result,indent=2),encoding='utf8')
    return result,FOLDER


def acquire():
    fixed,folder=plan()
    evidence=json.loads((folder/'evidence_registry.json').read_text(encoding='utf8'))
    images=folder/'source_figures';images.mkdir(parents=True,exist_ok=True)
    records=[]
    for panel in evidence['panels']:
        target=images/f'{panel["id"]}_full_figure.jpg'
        provenance=target.with_suffix('.json')
        if target.exists():
            if not provenance.exists():raise ValueError('Existing image has no provenance')
            row=json.loads(provenance.read_text());data=target.read_bytes()
            if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Figure changed')
        else:
            request=Request(panel['image_url'],headers={'User-Agent':'SCOPE-published-case-review/1.0'})
            with urlopen(request,timeout=45) as response:data=response.read(25*1024*1024+1)
            if len(data)>25*1024*1024:raise ValueError('Image size limit exceeded')
            with Image.open(BytesIO(data)) as image:
                if image.format not in ('JPEG','PNG'):raise ValueError('Unexpected response instead of figure')
                size=list(image.size);image.verify()
            row=dict(panel_id=panel['id'],target_panel=panel['target_panel'],case_group_id=panel['case_group_id'],
                source_url=panel['image_url'],local_path=str(target.resolve()),sha256=hashlib.sha256(data).hexdigest(),
                image_size=size,published_panel_label=panel['published_panel_label'],
                training_target=None,panel_crop_verified=False,eligible_for_training=False,
                visual_identity_verified=False,image_url_status=panel['image_url_status'])
            temporary=target.with_suffix('.tmp');temporary.write_bytes(data);temporary.replace(target)
            provenance.write_text(json.dumps(row,indent=2),encoding='utf8')
        records.append(row)
        print('다운로드:',panel['id'],'| 대상:',panel['target_panel'])
    (images/'download_manifest.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print('새 보고 사례1개 · Figure1 원본의 정체와 위치를 먼저 확인하세요.')
    print('E/F 식별값·기준 고정 · 점수 계산·학습 없음')
    return records,images


def show(folder=FOLDER/'source_figures'):
    from IPython.display import display
    records=json.loads((Path(folder)/'download_manifest.json').read_text())
    for row in records:
        path=Path(row['local_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Figure changed')
        print(row['panel_id'],'| 사용할 부분:',row['target_panel'])
        with Image.open(path) as image:
            preview=image.convert('RGB');preview.thumbnail((1100,1100))
        display(preview)
