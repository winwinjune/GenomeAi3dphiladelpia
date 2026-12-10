"""Read saved results only. Never infer missing scores or pool patient timepoints."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'outputs/real_evidence_v26'
E = 'E_length_negative_shape_positive'
F = 'F_style_augmented_fit_same_calibration'
PLAN = 'outputs/paper_evidence_v23/fixed_model_plan.json'
V6 = 'outputs/invariant_training_v6/20261121_235210_475417/report.json'
V12 = 'outputs/style_training_v12/20261122_155730_471528/report.json'
PAPERS = [
    'outputs/paper_evidence_v17/mask_review_v19/scores_20261122_225710_439084.json',
    'outputs/paper_evidence_v20/mask_review_v22/scores_20261123_000011_016741.json',
    'outputs/paper_evidence_v23/mask_review_v25/scores_20261123_003321_091358.json',
]
CONTROL = 'outputs/source_matched_controls_v13/grayscale_candidate/mask_review_v15/scores_20261122_170046_581274.json'
REVIEWED = 'outputs/remaining_reference_review_v27/scores_20261123_012225_243343.json'


def build():
    inputs = {}
    def read(relative):
        path = ROOT/relative
        data = path.read_bytes()
        inputs[relative] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    plan = read(PLAN)
    heads = plan['heads']
    v6 = read(V6); v12 = read(V12)
    if v12['baseline_head_sha256'] != heads[E]['sha256']:
        raise ValueError('Baseline model identity mismatch')
    for name, head in heads.items():
        if hashlib.sha256(Path(head['path']).read_bytes()).hexdigest() != head['sha256']:
            raise ValueError('Fixed model changed: '+name)
    def point(name, value, threshold, flag, origin):
        if threshold != heads[name]['threshold'] or bool(flag) != (value > threshold):
            raise ValueError('Threshold or stored decision mismatch')
        return dict(score=value, threshold=threshold, exceeds_threshold=bool(flag),
                    model_sha256=heads[name]['sha256'], result_file=origin)

    rows = []
    paper_groups = {
        'Mroczkowska_2022_patient':'doi:10.1186/s12920-022-01169-0:case1',
        'Vinhas_2018_patient':'doi:10.3324/haematol.2018.192534:case1',
    }
    reviewed = {r['source']: {} for r in v12['evaluations'][E]['results']
                if r['cohort']=='reviewed_reference' and r['style']=='baseline'}
    for name in (E,F):
        ev = v12['evaluations'][name]
        for r in ev['results']:
            if r['cohort']=='reviewed_reference' and r['style']=='baseline':
                reviewed[r['source']][name] = point(name,r['score'],ev['threshold'],r['flagged'],V12)
    baseline = v6['evaluations'][E]
    for r in baseline['reference_results']:
        source = r['source']
        has_review = source in reviewed
        models = reviewed[source] if has_review else {
            E:point(E,r['score'],baseline['threshold'],r['flagged'],V6), F:None}
        rows.append(dict(source=source, expected_panel_label=1,
            label_provenance='paper_registry_v17' if source in paper_groups else 'legacy_reference_source_label_not_reaudited_here',
            group_id=paper_groups.get(source,'source:'+source),
            patient_link_verified=source in paper_groups,
            mask_status='user_reviewed' if has_review else 'model_masks_not_user_approved',
            models=models))

    for relative in PAPERS:
        report=read(relative)
        if report['status']!='complete':raise ValueError('Incomplete paper result')
        grouped={}
        for r in report['results']:
            name=r['model']
            if report['head_sha256'][name]!=heads[name]['sha256']:
                raise ValueError('Paper head mismatch')
            row=grouped.setdefault(r['source'],dict(source=r['source'],
                expected_panel_label=r['published_panel_label'],
                label_provenance='author_reported_panel_label',group_id=r['case_group_id'],
                patient_link_verified=True,mask_status='user_reviewed',models={}))
            row['models'][name]=point(name,r['score'],r['threshold'],r['exceeds_threshold'],relative)
        rows.extend(grouped.values())
    control=read(CONTROL)
    row=dict(source=control['source'],expected_panel_label=0,
        label_provenance='catalogue_normal_not_same_acquisition_batch_confirmed',
        group_id='source:'+control['source'],patient_link_verified=False,
        mask_status='user_reviewed',models={})
    for r in control['results']:
        if r['head_sha256']!=heads[r['model']]['sha256']:raise ValueError('Control head mismatch')
        row['models'][r['model']]=point(r['model'],r['score'],r['threshold'],r['exceeds_threshold'],CONTROL)
    rows.append(row)
    latest=read(REVIEWED)
    if latest['status']!='complete_with_frame_review':raise ValueError('Unexpected reference result status')
    for name in (E,F):
        if latest['head_sha256'][name]!=heads[name]['sha256']:raise ValueError('Reviewed reference model mismatch')
    review_folder=(ROOT/REVIEWED).parent
    if hashlib.sha256((review_folder/'framing_policy_v28.json').read_bytes()).hexdigest()!=latest['framing_policy_sha256']:
        raise ValueError('Framing policy changed')
    index={r['source']:r for r in rows}
    for source in ('T922_CML','Vinhas_2018_patient','Wellcome'):
        row=index[source]
        row['previous_automask_models']=row['models']
        row['models']={E:None,F:None}
        row['mask_status']='user_reviewed'
        row['sensitivity_models']={}
    for key in ('results','sensitivity_results'):
        for r in latest[key]:
            row=index[r['source']];name=r['model']
            if row['group_id']!=r['case_group_id']:raise ValueError('Reference grouping changed')
            for version in r['mask_versions']:
                path=review_folder/'records'/version['id']/version['mask_file']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=version['sha256']:
                    raise ValueError('Reviewed mask version changed')
            value=point(name,r['score'],r['threshold'],r['exceeds_threshold'],REVIEWED)
            value.update(canvas_side=r['canvas_side'],original_canvas_side=r['original_canvas_side'],
                framing_policy=r['framing_policy'],historical_frame_comparable=r['historical_frame_comparable'],
                mask_versions=r['mask_versions'],source_sha256=r['source_sha256'])
            row['models' if key=='results' else 'sensitivity_models'][name]=value
    for r in latest['review_cases']:
        index[r['source']]['primary_frame_status']=r['status']
        index[r['source']]['frame_review']=r
    for source in ('T922_CML','Vinhas_2018_patient'):
        if any(index[source]['models'][name] is None for name in (E,F)):
            raise ValueError('Missing fixed-frame comparison')
    if set(index['Wellcome']['sensitivity_models'])!={E,F}:
        raise ValueError('Missing alternative-frame comparison')
    if len(rows)!=13 or len({r['source'] for r in rows})!=13:
        raise ValueError('Expected thirteen distinct source panels')
    normal_summary={name:v12['evaluations'][name]['summary']['validation']['original']['baseline']
                    for name in (E,F)}
    result=dict(schema='real_evidence_v26',recorded_on='2026-11-23',rows=rows,
        fixed_heads=heads,input_files_sha256=inputs,normal_validation_development=normal_summary,
        normal_validation_E_operational=baseline['normal37_operational'],
        missing_F_sources=[r['source'] for r in rows if r['models'].get(F) is None and not r.get('primary_frame_status')],
        primary_frame_held_sources=[r['source'] for r in rows if r.get('primary_frame_status')],
        patient_count=None,patient_count_note='Unknown patient links in legacy sources; timepoints share groups',
        training_started=False,new_inference_started=False)
    FOLDER.mkdir(parents=True,exist_ok=True)
    (FOLDER/'comparison.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    lines=['# 실제 사례·정상 대조 통합표','',
        '2026-11-23. 저장 결과만 통합했으며 새 추론·학습·기준 조정은 하지 않았다.', '',
        '| 출처 / 시점 | 패널 라벨 | 마스크 | E 점수 / 초과 | F 점수 / 초과 | 그룹 |',
        '|---|---:|---|---|---|---|']
    def cell(p):
        return '미평가' if p is None else f"{p['score']:.3f} / {'초과' if p['exceeds_threshold'] else '미초과'}"
    for r in rows:
        ec=cell(r['models'].get(E));fc=cell(r['models'].get(F))
        if r.get('primary_frame_status'):ec=fc='기존 화면 초과·보류'
        lines.append(f"| {r['source']} | {r['expected_panel_label']} | {'사용자 검토' if r['mask_status']=='user_reviewed' else '자동 초안·미승인'} | {ec} | {fc} | {r['group_id']} |")
    lines+=['','## 화면 변경 탐색 — 기본 비교표와 분리','',
        '| 출처 | 기존 화면 → 탐색 화면 | E 점수 / 초과 | F 점수 / 초과 |',
        '|---|---|---|---|']
    for r in rows:
        if r.get('sensitivity_models'):
            e=r['sensitivity_models'][E];f=r['sensitivity_models'][F]
            lines.append(f"| {r['source']} | {e['original_canvas_side']}px → {e['canvas_side']}px | {cell(e)} | {cell(f)} |")
    lines+=['','Wellcome의 수정 마스크 회전 길이398px가 기존383px를 넘었다. 원본 상자의 최대 대각선 ceil+12로 고정한479px 화면에서 별도로 계산했다. 화면 변경은 입력 배율을 바꾸므로 기존 점수와 직접 비교하거나 기본 결과를 대체하지 않는다.']
    lines+=['', 'E 기준 -0.025905; F 기준 0.452057. 점수는 진단 확률이 아니다.', '',
        '13개 출처 패널이며 13명의 독립 환자가 아니다. Liu 두 시점과 Massimino 세 시점은 각각 같은 환자다. 오래된 참고 출처 사이의 환자 연결은 모두 확인되지 않았다. 패널 라벨 근거 수준과 source별 결과 파일은 comparison.json에 보존했다.', '',
        '기존 세 참고사례(CELL Atlas CML/ALL, Mroczkowska)는 사용자 마스크 검토 후에도 E/F 모두 미초과다. 이번 검토 후 T922는 E/F 모두 초과했고 Vinhas는 모두 미초과다. 이전 자동 마스크 E점수는 comparison.json의 previous_automask_models에 보존했다. Vinhas의 이전0.936 초과는 현재 검토 후 결과로 유지되지 않았다.', '',
        'TVG 정상 검증 원본37장의 저장된 baseline 점수는 E/F 각각2장 초과다. 이 자료는 반복 사용한 개발 자료이고, E 운영 상태는 검토34/기준미달3이었다. 단순 점수 산출을 자동 분석 승인이나 임상 특이도로 해석하지 않는다.', '',
        '정상 추적 시점과 catalogue 정상 대조 모두 이번 저장 결과에서는 미초과다. 이 적은 표본과 수동 검토 입력만으로 임상 성능 또는 완전 자동 파이프라인 성능을 주장하지 않는다.', '',
        '우선 남은 작업: E/F 모두 놓친 CELL Atlas CML/ALL·Mroczkowska·Vinhas의 입력 품질과 모델 반응을 비교하고, E만 초과한 Liu/Ai 및 별도 화면의 Wellcome 차이를 분석한다. 현재 결과로 F교체나 임계값 하향을 결정하지 않는다.']
    (FOLDER/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('통합 완료:',len(rows),'패널; F 미평가:',', '.join(result['missing_F_sources']) or '없음')
    print('기존 화면 보류:',', '.join(result['primary_frame_held_sources']) or '없음')
    print('저장:',FOLDER/'comparison.md')
    return result,FOLDER


def show(folder=FOLDER):
    from IPython.display import Markdown,display
    display(Markdown((Path(folder)/'comparison.md').read_text(encoding='utf8')))
