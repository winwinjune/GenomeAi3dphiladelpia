"""Build an author-reported panel-label ledger, separate from pixel annotations."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request,urlopen

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'outputs/paper_evidence_v17'


def load():
    registry=json.loads((FOLDER/'evidence_registry.json').read_text(encoding='utf8'))
    articles={a['article_id']:a for a in registry['articles']}
    panels=registry['panels']
    if len({p['id'] for p in panels})!=len(panels):raise ValueError('Duplicate panel ID')
    assignments={}
    for panel in panels:
        if panel['article_id'] not in articles or not panel['case_group_id']:
            raise ValueError('Missing paper/case provenance')
        if panel['published_panel_label'] not in (0,1):raise ValueError('Unknown published panel label')
        split=panel['split_assignment']
        if split is not None:
            previous=assignments.setdefault(panel['case_group_id'],split)
            if previous!=split:raise ValueError('Same published patient crosses splits')
        if panel['eligible_for_training']:
            raise ValueError('This evidence ledger has not approved pixel inputs for training')
    return registry


def build():
    registry=load();rows=[]
    known=json.loads((ROOT/'work/published_case_sources.json').read_text(encoding='utf8'))
    for panel in registry['panels']:
        row=dict(panel)
        if panel['existing_local_path']:
            path=ROOT/panel['existing_local_path']
            if not path.exists():raise ValueError('Expected reused local figure is missing')
            row['local_image_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            row['local_image_path']=str(path.resolve())
            key=panel['existing_box_source'].split(':')[-1]
            row['project_boxes']=known[key]['boxes']
            row['project_box_provenance']='Existing project annotations; not publisher-supplied pixel coordinates'
        rows.append(row)
    report=dict(schema=registry['schema'],papers=len(registry['articles']),
        case_groups=len({r['case_group_id'] for r in rows}),panels=len(rows),
        published_positive_panels=sum(r['published_panel_label']==1 for r in rows),
        published_normal_followup_panels=sum(r['published_panel_label']==0 for r in rows),
        new_case_groups=len({r['case_group_id'] for r in rows if not r['already_reused_in_development']}),
        registry_sha256=hashlib.sha256((FOLDER/'evidence_registry.json').read_bytes()).hexdigest(),
        panel_records=rows,training_started=False,limitations=registry['limitations'])
    (FOLDER/'linked_evidence.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(f'논문 {report["papers"]}편 / 보고 사례 {report["case_groups"]}개 / 그림 패널 {report["panels"]}개')
    for row in rows:
        print(row['id'],'|',row['panel'],'| 논문 라벨',row['published_panel_label'],'| group',row['case_group_id'])
    print('라벨0은 치료 후 정상 핵형 패널이며 건강인 대조를 뜻하지 않습니다.')
    print('픽셀별 절단점은 미주석 · 학습/분할 배정 없음 · CHROMA40개 라벨은 변경하지 않았습니다.')
    print('저장:',FOLDER)
    return report,FOLDER


def acquire_new_figures():
    """Fetch the two new figures for viewing; Fig4A crop must still be located."""
    registry=load();folder=FOLDER/'new_figures';folder.mkdir(parents=True,exist_ok=True)
    records=[]
    for panel in registry['panels']:
        if panel['already_reused_in_development']:continue
        target=folder/(panel['id']+'_full_figure.jpg')
        metadata_file=target.with_suffix('.json')
        if target.exists():
            if not metadata_file.exists():raise ValueError('Existing figure lacks download provenance')
            record=json.loads(metadata_file.read_text(encoding='utf8'));data=target.read_bytes()
            if record['sha256']!=hashlib.sha256(data).hexdigest():raise ValueError('Figure changed')
        else:
            request=Request(panel['image_url'],headers={'User-Agent':'SCOPE-paper-panel-review/1.0'})
            with urlopen(request,timeout=45) as response:data=response.read(25*1024*1024+1)
            if len(data)>25*1024*1024:raise ValueError('Figure exceeds limit')
            with Image.open(BytesIO(data)) as image:
                if image.format not in ('JPEG','PNG'):raise ValueError('Expected a figure image')
                size=list(image.size);image.verify()
            record=dict(panel_id=panel['id'],case_group_id=panel['case_group_id'],
                panel_scope=panel['panel'],url=panel['image_url'],local_path=str(target.resolve()),
                sha256=hashlib.sha256(data).hexdigest(),image_size=size,
                panel_crop_verified=False,training_target=None,eligible_for_training=False)
            temp=target.with_suffix('.tmp');temp.write_bytes(data);temp.replace(target)
            metadata_file.write_text(json.dumps(record,indent=2),encoding='utf8')
        records.append(record)
        print('다운로드:',panel['id'],'| 대상',panel['panel'],'| 같은 환자 그룹 유지')
    (folder/'download_manifest.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    return records,folder


def show_new(folder=FOLDER/'new_figures'):
    from IPython.display import display
    records=json.loads((Path(folder)/'download_manifest.json').read_text())
    for record in records:
        path=Path(record['local_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Figure changed')
        print(record['panel_id'],'| 대상:',record['panel_scope'])
        with Image.open(path) as image:
            preview=image.convert('RGB');preview.thumbnail((1100,1100))
        display(preview)
