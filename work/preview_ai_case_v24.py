"""Original-coordinate drafts for one G-band panel of one reported patient."""
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/paper_evidence_v23'
FOLDER = SOURCE / 'panel_crops_v24'
CONFIG = {
    'Fig1': dict(parent='Ai_2015_Fig1', label=1, panel=[0,0,1795,1225],
        boxes={'9': [[787,438,868,630],[887,438,966,645]],
               '22': [[1003,1085,1075,1185],[1086,1084,1138,1156]]}),
}


def preview():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    downloads = {r['panel_id']: r for r in json.loads(
        (SOURCE/'source_figures/download_manifest.json').read_text(encoding='utf8'))}
    FOLDER.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(4, 2, figsize=(7, 11))
    for column, (timepoint, config) in enumerate(CONFIG.items()):
        entry = downloads[config['parent']]
        path = Path(entry['local_path'])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry['sha256']:
            raise ValueError('Source figure changed')
        with Image.open(path) as image:
            photo = image.convert('RGB')
        if list(photo.size) != entry['image_size']:
            raise ValueError('Source dimensions changed')
        panel_file = FOLDER / f'{timepoint}_Gband_panel.png'
        photo.crop(config['panel']).save(panel_file)
        left, top, right, bottom = config['panel']
        for row, (number, index, box) in enumerate(
                (n, i, b) for n in ('9','22') for i,b in enumerate(config['boxes'][n])):
            x1,y1,x2,y2 = box
            if not (left <= x1 < x2 <= right and top <= y1 < y2 <= bottom):
                raise ValueError('Crop outside selected G-band panel')
            bounds = [max(left,x1-30),max(top,y1-30),min(right,x2+30),min(bottom,y2+30)]
            crop = photo.crop(box)
            filename = FOLDER / f'{timepoint}_chr{number}_{index+1}.png'
            crop.save(filename)
            ax = axes[row,column*2]
            ax.imshow(photo.crop(bounds))
            ax.add_patch(Rectangle((x1-bounds[0],y1-bounds[1]),x2-x1,y2-y1,
                                   fill=False,color='#ef4444'))
            ax.set_title(f'{timepoint}\nchr{number} #{index+1} context',fontsize=9)
            axes[row,column*2+1].imshow(crop)
            axes[row,column*2+1].set_title(f'Original crop {crop.size}',fontsize=9)
            rows.append(dict(panel_id=f'Ai_2015_{timepoint}', parent_panel_id=config['parent'],
                timepoint=timepoint,case_group_id=entry['case_group_id'],source_path=str(path),
                source_sha256=digest,panel_box_original=config['panel'],gband_panel_file=str(panel_file),
                chromosome=f'chr{number}',index=index,box_xyxy_original=box,
                box_xyxy_in_panel=[x1-left,y1-top,x2-left,y2-top],crop_file=str(filename),
                source_panel_label=config['label'],individual_chromosome_abnormal_label=None,
                pixel_breakpoint=None,training_target=None,eligible_for_training=False,
                annotation_provenance='project_visual_coordinate_draft_not_publisher_pixel_annotation'))
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle('Ai 2015: ONE reported patient, Figure 1\nG-band only; context boxes are drafts; no masks, model scores or training',fontsize=12)
    fig.tight_layout()
    fig.savefig(FOLDER/'preview.png',dpi=130)
    plt.close(fig)
    report = dict(case_groups=1,source_panels=1,rows=rows,
        fixed_model_plan_sha256=hashlib.sha256((SOURCE/'fixed_model_plan.json').read_bytes()).hexdigest(),
        coordinate_status='draft_for_visual_review',
        limitations=['One positive panel does not establish diagnostic performance',
                     'No pictured negative follow-up included',
                     'No per-chromosome derivative or molecular breakpoint labels assigned',
                     'Cross-panel pixel lengths are not biological length comparisons'])
    (FOLDER/'crop_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('보고사례 1명 · 양성 패널 1장 · 원본 좌표 조각 4개')
    print('위치 검토용 초안 · 마스크·점수 계산·학습 없음')
    print('저장:', FOLDER)
    return report,FOLDER


def show(folder=FOLDER):
    from IPython.display import Image as DisplayImage, display
    display(DisplayImage(filename=str(Path(folder)/'preview.png')))
