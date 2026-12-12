
{
  const form = document.getElementById('screening-form');
  const status = document.getElementById('screening-status');
  const preview = document.getElementById('screening-preview');
  const submit = form.querySelector('button');
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const file = document.getElementById('screening-photo').files[0];
    if (!file) return;
    const layout = document.getElementById('screening-layout').value;
    submit.disabled = true;
    preview.hidden = true;
    status.textContent = '사진 분석 중…';
    try {
      const response = await fetch('/analyze/' + layout, {method: 'POST', body: file});
      const result = await response.json();
      if (!response.ok) throw Error(result.error);
      const reason = result.reason === 'pair_count' ? '9번·22번이 각각 두 개씩 필요합니다.' :
        result.reason === 'overlapping_boxes' ? '검출 상자가 크게 겹칩니다.' : '염색체 길이 또는 밴드를 측정하지 못했습니다.';
      status.textContent = result.status === 'review' ? '검토 필요 · ' + reason :
        (result.status === 'suspect' ? '전좌 의심' : '의심 기준 미충족')
          + ' · 점수 ' + result.score.toFixed(3) + ' · 기준 ' + result.threshold.toFixed(3);
      const bitmap = await createImageBitmap(file);
      try {
        const [width, height] = result.size;
        const scale = Math.min(1, 900 / Math.max(width, height));
        preview.width = Math.round(width * scale);
        preview.height = Math.round(height * scale);
        const context = preview.getContext('2d');
        context.drawImage(bitmap, 0, 0, preview.width, preview.height);
        context.lineWidth = 2;
        context.font = '13px sans-serif';
        for (const [number, boxes] of Object.entries(result.boxes)) {
          for (const box of boxes) {
            const [x1, y1, x2, y2] = box.map(value => value * scale);
            const candidate = String(box) === String(result.candidates?.[number]);
            const text = candidate ? 'der(' + number + ') candidate' : 'chr' + number;
            context.strokeStyle = candidate ? '#9e0034' : number === '9' ? '#005fcc' : '#9b4900';
            context.strokeRect(x1, y1, x2 - x1, y2 - y1);
            context.fillStyle = '#fff';
            context.fillRect(x1, Math.max(0, y1 - 17), context.measureText(text).width + 4, 16);
            context.fillStyle = context.strokeStyle;
            context.fillText(text, x1 + 2, Math.max(13, y1 - 4));
          }
        }
        preview.hidden = false;
      } finally {
        bitmap.close();
      }
    } catch (error) {
      status.textContent = '분석 실패 · ' + error.message;
    } finally {
      submit.disabled = false;
    }
  });
}
