"""Coordinate preview for one catalogue-normal image; no automatic mask approval."""
import json
from pathlib import Path

from PIL import Image

from acquire_source_control_v13 import OUTPUT
from train_synthetic_pair_v2 import sha256

SOURCE_FOLDER=OUTPUT/'grayscale_candidate'
EXPECTED_SHA='3e60ccd66c78f664f5212fb6e50742ead798cdc2ce79fd6aa54c28d9b11635f9'
BOXES={'9':[[1170,900,1295,1175],[1300,900,1405,1155]],
       '22':[[1530,1830,1605,1975],[1610,1830,1710,1975]]}


def preview(boxes=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    record=json.loads((SOURCE_FOLDER/'normal_source.json').read_text(encoding='utf8'))
    path=Path(record['image_path'])
    if sha256(path)!=EXPECTED_SHA or record['image_sha256']!=EXPECTED_SHA:
        raise ValueError('Coordinates belong to a different source image')
    with Image.open(path) as source:photo=source.convert('RGB')
    if photo.size!=(2560,2279):raise ValueError('Source dimensions changed')
    boxes=BOXES if boxes is None else boxes
    if set(boxes)!={'9','22'} or any(len(boxes[n])!=2 for n in boxes):raise ValueError('Need two boxes per number')
    folder=SOURCE_FOLDER/'crop_preview_v14'
    folder.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,4,figsize=(12,7))
    rows=[]
    for col,(number,index,box) in enumerate((n,i,b) for n in ('9','22') for i,b in enumerate(boxes[n])):
        if len(box)!=4 or any(type(v)is not int for v in box):raise ValueError('Use four integer coordinates')
        x1,y1,x2,y2=box
        if not(0<=x1<x2<=photo.width and 0<=y1<y2<=photo.height):raise ValueError('Invalid box bounds')
        margin=75
        left,top=max(0,x1-margin),max(0,y1-margin)
        context=photo.crop((left,top,min(photo.width,x2+margin),min(photo.height,y2+margin)))
        axes[0,col].imshow(context)
        axes[0,col].add_patch(Rectangle((x1-left,y1-top),x2-x1,y2-y1,fill=False,color='#f97316',linewidth=1))
        axes[0,col].set_title(f'chr{number} #{index+1} | context',fontsize=10)
        crop=photo.crop(box)
        axes[1,col].imshow(crop)
        axes[1,col].set_title(f'Original crop {crop.size}',fontsize=10)
        for row in (0,1):axes[row,col].axis('off')
        filename=f'normal_chr{number}_{index+1}.png'
        crop.save(folder/filename)
        rows.append(dict(chromosome=f'chr{number}',index=index,box_xyxy=list(box),crop_file=filename,
                         coordinate_provenance='assistant_visual_draft_not_user_confirmed'))
    fig.suptitle('Catalogue-normal male 46,XY | source image coordinates\nCrop location preview only; no segmentation or model scores',fontsize=12)
    fig.tight_layout();fig.savefig(folder/'preview.png',dpi=135);plt.close(fig)
    manifest=dict(source_id=record['source_id'],source_sha256=EXPECTED_SHA,source_path=str(path),
        source_size=list(photo.size),source_metadata=str(SOURCE_FOLDER/'normal_source.json'),
        usage='exploratory_control_only_do_not_train',patient_id=None,acquisition_batch=None,
        visual_representation='grayscale_bands_visible_stain_protocol_unverified',
        crop_review_status='assistant_draft_pending_user_view',rows=rows,
        limitations=['One source image, not an independent validation cohort',
                     'Image appears to contain cutout outlines/background processing',
                     'No automatic mask, clinical diagnosis, model fitting, or deployment'])
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('9번·22번 추출 위치 미리보기:',folder)
    print('아직 마스크 생성·점수 계산·학습 없음')
    return manifest,folder


def show(folder=SOURCE_FOLDER/'crop_preview_v14'):
    from IPython.display import display,Image as DisplayImage
    display(DisplayImage(filename=str(Path(folder)/'preview.png')))
