"""Download pinned public singleton examples for inspection, never infer t(9;22)."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from io import BytesIO
from pathlib import Path
from urllib.request import Request,urlopen

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'outputs/chroma_structural_samples_v16'


def verify(data,entry):
    blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    if len(data)!=entry['bytes'] or blob!=entry['git_blob_sha']:
        raise ValueError(f'Git blob identity mismatch: {entry["path"]}')
    with Image.open(BytesIO(data)) as image:
        if image.format!='PNG':raise ValueError('Expected PNG chromosome crop')
        size=list(image.size);mode=image.mode;image.verify()
    with Image.open(BytesIO(data)) as image:
        pixels=np.asarray(image.convert('RGB'),dtype=np.int16)
    color_fraction=float(np.mean(pixels.max(2)-pixels.min(2)>20))
    return dict(git_blob_sha=blob,sha256=hashlib.sha256(data).hexdigest(),
                image_size=size,image_mode=mode,color_pixel_fraction=color_fraction)


def acquire():
    inventory_file=FOLDER/'source_inventory.json'
    inventory=json.loads(inventory_file.read_text(encoding='utf8'))
    entries=inventory['files']
    if len(entries)!=40 or len({e['path'] for e in entries})!=40:
        raise ValueError('Expected 40 distinct pinned examples')
    def download(entry):
        if entry['chromosome'] not in ('chr9','chr22') or entry['directory_label'] not in ('normal','abnormal'):
            raise ValueError('Unexpected source label')
        name=Path(entry['path']).name
        if name not in {f'{i}.png' for i in range(10)}:raise ValueError('Unexpected source filename')
        target=FOLDER/'images'/entry['chromosome']/entry['directory_label']/name
        if target.exists():data=target.read_bytes()
        else:
            request=Request(entry['download_url'],headers={'User-Agent':'SCOPE-dataset-inspection/1.0'})
            with urlopen(request,timeout=40) as response:data=response.read(4*1024*1024+1)
            if len(data)>4*1024*1024:raise ValueError('Unexpected download size')
        checked=verify(data,entry)
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            temp=target.with_suffix('.tmp');temp.write_bytes(data);temp.replace(target)
        return entry | checked | dict(local_path=str(target.resolve()))
    # Inspection downloads only. No remote code is imported or executed.
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(download,entries))
    duplicates={}
    for row in rows:duplicates.setdefault(row['sha256'],[]).append(row['path'])
    report=dict(repository=inventory['repository'],commit=inventory['commit'],
        inventory_sha256=hashlib.sha256(inventory_file.read_bytes()).hexdigest(),
        retrieved_at_utc=datetime.now(timezone.utc).isoformat(),files=rows,
        counts={f'{n}/{label}':sum(r['chromosome']==n and r['directory_label']==label for r in rows)
                for n in ('chr9','chr22') for label in ('normal','abnormal')},
        duplicate_groups=[paths for paths in duplicates.values() if len(paths)>1],
        t_9_22_verified_images=0,patient_grouping_available=False,cell_pairing_available=False,
        training_started=False,independent_test_eligible=False,
        limitations=inventory['limitations'])
    (FOLDER/'acquisition_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    _galleries(rows,FOLDER)
    print('확인한 예제:',report['counts'])
    print('SHA 중복 그룹:',len(report['duplicate_groups']))
    print('t(9;22) 확정 라벨/환자·세포·상동쌍 연결은 미확인 · 학습하지 않았습니다.')
    print('저장:',FOLDER)
    return report,FOLDER


def _galleries(rows,folder):
    import matplotlib.pyplot as plt
    for number in ('chr9','chr22'):
        fig,axes=plt.subplots(2,10,figsize=(16,5))
        for i,label in enumerate(('normal','abnormal')):
            group=sorted([r for r in rows if (r['chromosome'],r['directory_label'])==(number,label)],
                         key=lambda r:int(Path(r['path']).stem))
            for ax,row in zip(axes[i],group):
                path=Path(row['local_path'])
                if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Downloaded image changed')
                with Image.open(path) as image:ax.imshow(image.convert('RGB'))
                ax.set_xticks([]);ax.set_yticks([])
                ax.set_title(f'{label}/{path.name}\n{row["image_size"]}',fontsize=7)
        fig.suptitle(f'CHROMA public {number} singleton examples | directory labels only\nDisplay zoom differs per crop; abnormal does not mean t(9;22); patient/cell links unknown',fontsize=10)
        fig.tight_layout();fig.savefig(folder/f'gallery_{number}.png',dpi=120);plt.close(fig)


def show(folder=FOLDER):
    from IPython.display import display,Image as DisplayImage
    for number in ('chr9','chr22'):
        display(DisplayImage(filename=str(Path(folder)/f'gallery_{number}.png')))
