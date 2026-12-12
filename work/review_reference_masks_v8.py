"""Separate reference-mask review; never exports these evaluation masks to training."""
import importlib.util
import json
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from audit_reference_misses_v7 import MODEL, ROOT
from compare_segmented_translocation_v3 import prepare_case, upright_mask, synth
from evaluate_box_mask_v1 import Predictor
from evaluate_normal37_v3 import score
from train_synthetic_pair_v2 import ImageFeatures, reference_cases, sha256

DEFAULT_AUDIT = ROOT / 'outputs/reference_miss_audit_v7/20261122_001952_641349'


def context(audit_folder):
    audit = json.loads((Path(audit_folder)/'report.json').read_text())
    training_folder = Path(audit['input_training'])
    training = json.loads((training_folder/'report.json').read_text())
    expansion = json.loads((Path(training['input_expansion'])/'report.json').read_text())
    baseline = json.loads((Path(expansion['input_comparison'])/'report.json').read_text())
    segmentation = Path(baseline['segmentation_folder'])
    if sha256(segmentation/'best.pt') != training['segmentation_checkpoint_sha256']:
        raise ValueError('Segmentation checkpoint changed')
    from scope_paths import encoder_path
    encoder = encoder_path()  # C:\chromosome_ai on the development PC; optional in a repository copy
    if encoder.exists() and sha256(encoder) != training['encoder_checkpoint_sha256']:
        raise ValueError('Encoder checkpoint changed')
    if sha256(training_folder/f'{MODEL}_head.npz') != audit['head_sha256']:
        raise ValueError('Classification head changed')
    return audit, training_folder, segmentation


def prepare(audit_folder=DEFAULT_AUDIT):
    """Save model-mask drafts, not approvals, in a separate reference-only store."""
    audit_folder = Path(audit_folder)
    audit, training_folder, segmentation = context(audit_folder)
    folder = audit_folder/'manual_review_v8'
    manifest_file = folder/'manifest.json'
    if manifest_file.exists():
        data = json.loads(manifest_file.read_text())
        if data['head_sha256'] != audit['head_sha256']:
            raise ValueError('Review belongs to a different model')
        print('기존 검토 폴더:', folder)
        return folder
    predictor = Predictor(segmentation)
    cases = reference_cases()
    tasks, sides = [], {}
    folder.mkdir(parents=True, exist_ok=True)
    for row in audit['cases']:
        name = row['source']
        case = cases[name]
        if sha256(case['path']) != row['input_sha256']:
            raise ValueError(f'Source changed: {name}')
        operations, _ = prepare_case(case, predictor)
        all_pieces = [operations[arm](None, box)[0] for arm in ('heuristic','learned')
                      for number in ('9','22') for box in case['boxes'][number]]
        sides[name] = max(max(p['gray'].shape) for p in all_pieces)+12
        with Image.open(case['path']) as source:
            photo = source.convert('RGB')
        for number in ('9','22'):
            for index, box in enumerate(case['boxes'][number]):
                predicted = predictor.predict(photo, box)
                task_id = f'{name}_chr{number}_{index}'
                mask_file = task_id+'_draft.png'
                Image.fromarray(predicted['selected'].astype(np.uint8)*255).save(folder/mask_file)
                tasks.append(dict(id=task_id,source=name,path=str(case['path']),
                    source_sha256=row['input_sha256'],split='reference_exploration',
                    cohort='reference_only_do_not_train',number=number,index=index,box=list(box),
                    bounds=list(predicted['old']['bounds']),draft_file=mask_file))
    manifest = dict(audit_folder=str(audit_folder.resolve()),head_sha256=audit['head_sha256'],
                    canvas_sides=sides,tasks=tasks,purpose='Reference sensitivity audit only; excluded from training')
    manifest_file.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('참고 마스크 초안:',len(tasks),'개 / 별도 저장:',folder)
    return folder


class ReviewStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder/'manifest.json').read_text())
        self.catalog = {t['id']:t for t in self.manifest['tasks']}
        # A private module namespace reuses the validated versioned RLE writer.
        # Its catalog and STORE are isolated from normal TRAIN annotations.
        spec = importlib.util.spec_from_file_location('_scope_reference_store',ROOT/'work/mask_annotation_store.py')
        self.storage = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.storage)
        self.storage.STORE = self.folder
        self.storage.catalog = lambda:self.catalog
        self.storage.item = self.item

    def tasks(self):
        return self.storage.tasks() | {'note':'Reference exploration only; never training labels'}

    def item(self, task_id):
        task = self.storage._task(task_id)
        if sha256(task['path']) != task['source_sha256']:
            raise ValueError('Source image changed')
        with Image.open(task['path']) as source:
            crop = source.crop(task['bounds']).convert('RGB')
        latest = self.storage._latest(task_id)
        mask_path = self.folder/task['draft_file']
        if latest and latest['status']=='reviewed':
            if latest['crop_bounds'] != task['bounds']:
                raise ValueError('Saved mask coordinates changed')
            mask_path = self.folder/'records'/task_id/latest['mask_file']
        with Image.open(mask_path) as image:
            mask = image.convert('L').copy()
        if mask.size != crop.size:
            raise ValueError('Mask dimensions changed')
        left,top = task['bounds'][:2]
        x1,y1,x2,y2 = task['box']
        return {k:task[k] for k in ('id','source','split','number','index','cohort')} | dict(
            image=self.storage._png(crop),mask=self.storage._png(mask),width=crop.width,height=crop.height,
            crop_bounds=task['bounds'],target_box=[x1-left,y1-top,x2-left,y2-top],
            status=latest['status'] if latest else 'draft',note=latest.get('note','') if latest else '')

    def save(self,payload):
        return self.storage.save(payload)


_server = None


def launch(folder, open_browser=True):
    """Start only the reference editor on an OS-selected loopback port."""
    global _server
    if _server is not None:
        _server.shutdown(); _server.server_close()
    store = ReviewStore(folder)
    source_count = len({t['source'] for t in store.catalog.values()})
    task_count = len(store.catalog)
    page = (ROOT/'work/mask_annotation.html').read_text(encoding='utf8')
    for old,new in [('학습용 염색체 윤곽 만들기','참고 사례 윤곽 검토 · 재채점용'),
                    ('정상 학습 사진만 사용합니다.',f'참고 원본 {source_count}장의 조각 {task_count}개입니다. 학습에 사용하지 않습니다.'),
                    ('학습 사진 목록','참고 사례 목록'),('· 학습 자료','· 참고 사례'),
                    ('현재 초안은 밝기와 연결 영역을 이용한 규칙 방식입니다.','현재 초안은 저장된 분할 모델의 예측입니다.')]:
        page = page.replace(old,new)
    page = page.replace('<a href="/">← 사진 분석으로</a>','')
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,value,html=False):
            data = value.encode('utf8') if html else json.dumps(value,ensure_ascii=False).encode('utf8')
            self.send_response(status)
            self.send_header('Content-Type','text/html; charset=utf-8' if html else 'application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers(); self.wfile.write(data)
        def allowed(self):
            host = f'127.0.0.1:{self.server.server_port}'
            return self.headers.get('Host')==host and self.headers.get('Origin',f'http://{host}')==f'http://{host}'
        def do_GET(self):
            if not self.allowed():return self.reply(403,{'error':'Local origin required'})
            route = urlparse(self.path)
            try:
                if route.path=='/':return self.reply(200,page,True)
                if route.path=='/annotation/tasks':return self.reply(200,store.tasks())
                if route.path=='/annotation/item':
                    return self.reply(200,store.item(parse_qs(route.query).get('id',[''])[0]))
                self.reply(404,{'error':'Unknown route'})
            except (ValueError,KeyError) as e:self.reply(400,{'error':str(e)})
        def do_POST(self):
            if not self.allowed():return self.reply(403,{'error':'Local origin required'})
            if self.path!='/annotation/save':return self.reply(404,{'error':'Unknown route'})
            try:
                count = int(self.headers.get('Content-Length','0'))
                if count<=0 or count>8_000_000:raise ValueError('Invalid payload size')
                with lock:
                    result = store.save(json.loads(self.rfile.read(count)))
                self.reply(200,result)
            except (ValueError,KeyError) as e:self.reply(400,{'error':str(e)})
    lock = threading.Lock()
    _server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    _server.daemon_threads = True
    threading.Thread(target=_server.serve_forever,daemon=True).start()
    url = f'http://127.0.0.1:{_server.server_port}/'
    print('참고 사례 검토:',url)
    if open_browser:webbrowser.open(url)
    return url


def rescore(folder):
    """Require all four current reviewed masks per case; keep head/threshold/canvas fixed."""
    store = ReviewStore(folder)
    audit,training_folder,_ = context(store.manifest['audit_folder'])
    if store.manifest['head_sha256'] != audit['head_sha256']:
        raise ValueError('Review model identity mismatch')
    with np.load(training_folder/f'{MODEL}_head.npz',allow_pickle=False) as f:
        head = {k:f[k].copy() for k in f.files}
    groups = {r['source']:[] for r in audit['cases']}
    pending = []
    for task in store.catalog.values():
        record = store.storage._latest(task['id'])
        if not record or record['status']!='reviewed':pending.append(task['id'])
        groups[task['source']].append((task,record))
    if pending:
        print(f'검토 저장 필요: {len(pending)}/12개. 판단 어려움은 재채점에서 보류합니다.')
        return {'status':'needs_review','pending':pending},None
    prepared = {}
    for source,tasks in groups.items():
        if len(tasks)!=4:raise ValueError('Expected exactly four crops per case')
        pieces,versions = [],[]
        for task,record in tasks:
            store.item(task['id'])  # verifies source hash and coordinates
            with Image.open(task['path']) as photo:
                gray = np.asarray(photo.crop(task['bounds']).convert('L'),dtype=np.float32)
            with Image.open(store.folder/'records'/task['id']/record['mask_file']) as image:
                mask = np.asarray(image)>0
            if mask.shape!=gray.shape:raise ValueError('Reviewed mask shape mismatch')
            piece = upright_mask(gray,mask)
            if piece is None:raise ValueError('Reviewed mask cannot be rotated')
            pieces.append(piece)
            versions.append(dict(id=task['id'],mask_file=record['mask_file'],
                mask_sha256=sha256(store.folder/'records'/task['id']/record['mask_file'])))
        side = store.manifest['canvas_sides'][source]
        if any(max(p['gray'].shape)>side for p in pieces):
            raise ValueError(f'{source}: corrected shape exceeds fixed canvas; review required, no clipping applied')
        prepared[source] = pieces,versions,side
    encoder = ImageFeatures()
    rows = []
    for source,(pieces,versions,side) in prepared.items():
        value = score(encoder(synth.images(pieces,side)),head)
        old = next(r for r in audit['cases'] if r['source']==source)['saved_score']
        row = dict(source=source,before=old,after=value,delta=value-old,
                   flagged=value>float(head['threshold']),mask_versions=versions)
        rows.append(row)
        print(f'{source}: {old:.3f} → {value:.3f} | 기준 초과 {row["flagged"]}')
    result = dict(status='complete',threshold=float(head['threshold']),cases=rows,
        head_sha256=audit['head_sha256'],training_unchanged=True,
        limitation='Three reused development references; manual input sensitivity, not independent diagnostic accuracy')
    output = store.folder/('rescore_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print('비교 저장:',output)
    return result,output
