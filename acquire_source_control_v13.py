"""Acquire an attributed Wellcome normal karyogram for exploratory source controls.

No crops, disease labels, fitting, calibration, or automatic split assignment.
"""
import hashlib
import json
from datetime import datetime,timezone
from io import BytesIO
from pathlib import Path
from urllib.request import Request,urlopen

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'outputs/source_matched_controls_v13'
NORMAL=dict(source_id='Wellcome_B0004615',
    title='Normal male 46,XY human karyotype',
    source_url='https://wellcomecollection.org/works/pdf39ecb',
    image_url='https://iiif.wellcomecollection.org/image/B0004615/full/full/0/default.jpg',
    provider='Wessex Reg. Genetics Centre',repository='Wellcome Collection',
    license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',
    credit='Normal male 46,XY human karyotype. Wessex Reg. Genetics Centre. CC BY 4.0. Source: Wellcome Collection.',
    label_basis='Official collection title states normal male 46,XY karyotype',
    karyotype_label='46,XY (normal, per collection catalogue)',
    bcr_abl1_molecular_result=None,patient_id=None,acquisition_batch=None,
    group_id='wellcome:B0004615',usage='exploratory_control_only_do_not_train',
    independent_test=False,crop_review_status='not_started')

GRAYSCALE_CANDIDATE=NORMAL | dict(source_id='Wellcome_zd7rdetc_via_NHS',
    source_url='https://www.genomicseducation.hee.nhs.uk/genotes/knowledge-hub/karyotype/',
    catalogue_url='https://wellcomecollection.org/works/zd7rdetc/images?id=ysp6z895',
    image_url='https://www.genomicseducation.hee.nhs.uk/genotes/wp-content/uploads/2022/11/Normal-male-karyotype_Wellcome-Collection-CCBY4.0-scaled.jpg',
    label_basis='NHS GeNotes Figure 2 caption identifies a normal male karyotype and credits Wellcome, CC BY 4.0',
    credit='Normal male karyotype. Wellcome Collection, CC BY 4.0; reproduced by NHS England GeNotes.',
    group_id='wellcome:zd7rdetc',image_representation='candidate_pending_visual_review')


def validate_image(data):
    with Image.open(BytesIO(data)) as image:
        if image.format not in ('JPEG','PNG'):raise ValueError('Unexpected image format')
        if image.width<224 or image.height<224:raise ValueError('Insufficient image size')
        size=list(image.size)
        image.verify()
    return size


def representation_review(path,folder):
    """Conservative color screen; passing never establishes stain or suitability."""
    with Image.open(path) as image:
        sample=image.convert('RGB');sample.thumbnail((700,700))
    pixels=np.asarray(sample,dtype=np.int16)
    fraction=float(np.mean(pixels.max(2)-pixels.min(2)>20))
    excluded=fraction>.01
    record=dict(image_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        color_pixel_fraction=fraction,
        status='excluded_color_processed_or_color_annotations' if excluded else 'pending_visual_banding_review',
        eligible_for_training=False,eligible_for_direct_gband_comparison=False,
        reason='Color appearance differs from current grayscale G-band inputs' if excluded else
            'Low color content does not establish G-banding, patient independence, or comparable acquisition',
        raw_image_unchanged=True)
    (Path(folder)/'representation_review.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    return record


def acquire(folder=OUTPUT,*,source=NORMAL):
    """Run in the user's Jupyter kernel; save only in the workspace outputs folder."""
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/f'{source["source_id"]}_normal.jpg'
    existing_record=folder/'normal_source.json'
    if target.exists():
        if not existing_record.exists():raise ValueError('Existing image lacks provenance; do not overwrite')
        record=json.loads(existing_record.read_text(encoding='utf8'))
        if record['source_id']!=source['source_id']:raise ValueError('Existing provenance belongs to another source')
        data=target.read_bytes()
        if hashlib.sha256(data).hexdigest()!=record['image_sha256']:
            raise ValueError('Existing image differs from saved source hash')
        validate_image(data)
    else:
        request=Request(source['image_url'],headers={'User-Agent':'SCOPE-source-control-research/1.0'})
        limit=40*1024*1024
        with urlopen(request,timeout=45) as response:
            data=response.read(limit+1)
        if len(data)>limit:raise ValueError('Image exceeds download size limit')
        size=validate_image(data)
        record=source | dict(image_path=str(target.resolve()),image_size=size,
            image_sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),
            retrieved_at_utc=datetime.now(timezone.utc).isoformat())
        temp=target.with_suffix('.tmp');temp.write_bytes(data);temp.replace(target)
        existing_record.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
    positive=Path(r'C:\chromosome_ai\philadelphia_data\reference_images\wellcome_B0000302.jpg')
    comparison=dict(normal=record,
        existing_positive=dict(source_id='Wellcome_B0000302',
            source_url='https://wellcomecollection.org/works/t4dsq2x7',
            provider='Wessex Reg. Genetics Centre',label='catalogued t(9;22)',
            image_path=str(positive),available=positive.exists(),
            image_sha256=hashlib.sha256(positive.read_bytes()).hexdigest() if positive.exists() else None,
            usage='already_reused_reference_only'),
        matching=dict(same_collection=True,same_credited_provider=True,
            same_acquisition_batch='unknown',same_patient='unknown',same_imaging_conditions='unknown'),
        limitations=['One normal catalogue image and one reused positive do not form a training or independent test cohort',
            'Normal catalogue karyotype is not proof of molecular BCR::ABL1 negativity',
            'Patient and batch independence cannot be established from the catalogue',
            'Duplicate web reproductions/crops/versions must stay within the same source group',
            'No crops, masks, fitting, threshold changes, or website deployment in this acquisition step'])
    (folder/'source_comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2),encoding='utf8')
    quality=representation_review(target,folder)
    print('정상 대조 원본 저장:',target)
    print('크기:',record['image_size'],'| 출처: Wellcome / Wessex | CC BY 4.0')
    print('같은 촬영 조건은 미확인 · 탐색용 대조 · 아직 학습하지 않았습니다.')
    print('영상 검토:',quality['status'],'· 검토 완료 전 학습·직접 G-band 비교 제외')
    return record,folder


def acquire_gband_candidate():
    # Explicitly record why the previously suggested color image was rejected.
    old=OUTPUT/'Wellcome_B0004615_normal.jpg'
    if old.exists():representation_review(old,OUTPUT)
    return acquire(OUTPUT/'grayscale_candidate',source=GRAYSCALE_CANDIDATE)


def show(folder=OUTPUT):
    from IPython.display import display
    folder=Path(folder)
    record=json.loads((folder/'normal_source.json').read_text(encoding='utf8'))
    path=Path(record['image_path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record['image_sha256']:raise ValueError('Source changed')
    with Image.open(path) as image:
        preview=image.convert('RGB')
        preview.thumbnail((1100,1100))
    display(preview)
