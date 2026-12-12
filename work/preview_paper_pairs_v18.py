"""Map author-labelled panels to project crop coordinates without per-crop disease labels."""
import json
from pathlib import Path

from PIL import Image

import paper_evidence_v17 as evidence

CONFIG={
 'Liu_2016_Fig1':dict(size=[1677,1272],panel_box=[0,0,1677,1272],
    boxes={'9':[[775,450,840,610],[850,473,910,615]],
           '22':[[1048,1093,1108,1168],[1108,1103,1150,1150]]}),
 'Liu_2016_Fig4A':dict(size=[2126,962],panel_box=[0,0,1025,962],
    boxes={'9':[[474,342,518,432],[521,344,563,432]],
           '22':[[548,821,583,871],[585,821,621,871]]})}


def preview():
    import hashlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    registry=evidence.load()
    panels={r['id']:r for r in registry['panels']}
    download_file=evidence.FOLDER/'new_figures/download_manifest.json'
    downloads={r['panel_id']:r for r in json.loads(download_file.read_text())}
    folder=evidence.FOLDER/'panel_crops_v18';folder.mkdir(parents=True,exist_ok=True)
    records=[];fig,axes=plt.subplots(4,4,figsize=(11,10))
    for column,(panel_id,config) in enumerate(CONFIG.items()):
        downloaded=downloads[panel_id];path=Path(downloaded['local_path'])
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=downloaded['sha256']:raise ValueError('Source figure changed')
        with Image.open(path) as image:photo=image.convert('RGB')
        if list(photo.size)!=config['size']:raise ValueError('Coordinates belong to a different figure size')
        pleft,ptop,pright,pbottom=config['panel_box']
        panel_file=folder/f'{panel_id}_Gband_panel.png'
        photo.crop(config['panel_box']).save(panel_file)
        for i,(number,index,box) in enumerate((n,j,b) for n in ('9','22') for j,b in enumerate(config['boxes'][n])):
            x1,y1,x2,y2=box
            if not(pleft<=x1<x2<=pright and ptop<=y1<y2<=pbottom):raise ValueError('Crop outside G-band panel')
            margin=35
            bounds=[max(pleft,x1-margin),max(ptop,y1-margin),min(pright,x2+margin),min(pbottom,y2+margin)]
            context=photo.crop(bounds);crop=photo.crop(box)
            ax=axes[i,column*2];ax.imshow(context)
            ax.add_patch(Rectangle((x1-bounds[0],y1-bounds[1]),x2-x1,y2-y1,fill=False,color='#ef4444'))
            ax.set_title(f'{panel_id}\nchr{number} #{index+1} context',fontsize=9)
            axes[i,column*2+1].imshow(crop)
            axes[i,column*2+1].set_title(f'Original crop {crop.size}',fontsize=9)
            filename=f'{panel_id}_chr{number}_{index+1}.png';crop.save(folder/filename)
            records.append(dict(panel_id=panel_id,case_group_id=panels[panel_id]['case_group_id'],
                source_path=str(path),source_sha256=digest,panel_box_original=config['panel_box'],
                gband_panel_file=str(panel_file.resolve()),chromosome=f'chr{number}',index=index,
                box_xyxy_original=box,box_xyxy_in_panel=[x1-pleft,y1-ptop,x2-pleft,y2-ptop],
                crop_file=str((folder/filename).resolve()),source_panel_label=panels[panel_id]['published_panel_label'],
                individual_chromosome_abnormal_label=None,pixel_breakpoint=None,
                annotation_provenance='project_visual_coordinate_draft_not_publisher_pixel_annotation',
                training_target=None,eligible_for_training=False))
    for ax in axes.ravel():ax.axis('off')
    fig.suptitle('Same published case: Fig1 t(9;22), Fig4A normal follow-up\nG-band panels only; crop zoom differs; no masks, model scores, or training',fontsize=11)
    fig.tight_layout();fig.savefig(folder/'preview.png',dpi=135);plt.close(fig)
    report=dict(evidence_registry_sha256=hashlib.sha256((evidence.FOLDER/'evidence_registry.json').read_bytes()).hexdigest(),
        rows=records,case_groups=1,source_panels=2,coordinate_status='draft_for_visual_review',
        limitations=['Two timepoints of one patient, not independent positive/negative cases',
            'Panel-level translocation label is not the label of every chromosome crop',
            'Apparent cross-figure pixel lengths do not establish biological length differences',
            'Masks, individual derivative labels and breakpoint pixels are not approved'])
    (folder/'crop_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('논문 G-band 패널2개 / 원본 좌표 조각8개 / 같은 사례 그룹1개')
    print('Figure4B FISH 제외 · 개별 조각의 정상/파생 라벨은 미부여 · 학습 없음')
    print('저장:',folder)
    return report,folder


def show(folder=evidence.FOLDER/'panel_crops_v18'):
    from IPython.display import display,Image as DisplayImage
    display(DisplayImage(filename=str(Path(folder)/'preview.png')))
