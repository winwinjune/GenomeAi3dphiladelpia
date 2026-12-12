const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const page=fs.readFileSync('outputs/wellcome-candidate-review.html','utf8');
const [,data,script]=page.match(/<script id="specimen-data" type="application\/json">([^]*?)<\/script>\s*<script>([^]*?)<\/script>/);
function element() {
  const events={}; const attributes={};
  return {dataset:{}, style:{}, classList:{toggle(){}}, value:'100', getContext:()=>null, addEventListener:(event, action)=>events[event]=action,
    setAttribute:(k,v)=>attributes[k]=v, getAttribute:k=>attributes[k], click:()=>events.click({})};
}
const ids=new Map([...page.matchAll(/ id="([^"]+)"/g)].map(([,id])=>[id,element()]));
ids.get('specimen-data').textContent=data;
const numberButtons=['9','22'].map(number=>Object.assign(element(),{dataset:{number}}));
const boxes=[...page.matchAll(/class="candidate-box" value="([^"]+)"/g)]
  .map(([,value])=>Object.assign(element(),{value,hidden:true}));
assert.equal(boxes.length,2);
const document={getElementById:id=>ids.get(id), querySelectorAll:query=>({
  'button[data-mode]':[], 'button[data-number]':numberButtons, '.candidate-box':boxes
}[query]??[])};
vm.runInNewContext(script,{document,console:{warn(){}},window:{},atob});
assert.equal(boxes.every(box=>box.hidden),true);
ids.get('auto-analyze').click();
assert.equal(boxes.every(box=>!box.hidden),true);
assert.match(ids.get('analysis-result').textContent,/11\/11.*8\/11/);
assert.match(ids.get('right-title').textContent,/der\(9\)/);
assert.equal(ids.get('exchange-tip').textContent,'22번에서 온 구간');
boxes[1].click();
assert.match(ids.get('right-title').textContent,/검토 필요/);
assert.equal(ids.get('exchange-tip').textContent,'9번에서 온 구간');
assert.equal(boxes[1].getAttribute('aria-pressed'),'true');
assert.equal(ids.get('right-fallback').src,JSON.parse(data).measurements['22'][1].image);
boxes[0].click();
assert.equal(ids.get('exchange-bar').dataset.number,'9');
for (const pair of Object.values(JSON.parse(data).measurements)) for (const item of pair) {
  assert.ok(Buffer.from(item.mesh.vertices,'base64').length > 0);
  assert.ok(Buffer.from(item.mesh.triangles,'base64').length > 0);
}
console.log('Candidate buttons, model data, exchange diagrams and image fallback verified.');
