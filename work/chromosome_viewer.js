const data = JSON.parse(document.getElementById('specimen-data').textContent);
const get = id => document.getElementById(id);
const modelButtons = [...document.querySelectorAll('button[data-mode]')];
const numberButtons = [...document.querySelectorAll('button[data-number]')];
const depth = get('depth');
const zoom = get('zoom');
const sample = get('sample');

const vertexSource = `
  attribute vec3 position;
  attribute vec3 normal;
  attribute float band;
  uniform vec2 angles;
  uniform float depthScale, viewScale, aspect;
  varying vec3 surfaceNormal;
  varying float bandTone;

  vec3 rotate(vec3 p) {
    float cy = cos(angles.x), sy = sin(angles.x);
    float cx = cos(angles.y), sx = sin(angles.y);
    vec3 y = vec3(cy*p.x + sy*p.z, p.y, -sy*p.x + cy*p.z);
    return vec3(y.x, cx*y.y - sx*y.z, sx*y.y + cx*y.z);
  }

  void main() {
    vec3 p = rotate(vec3(position.xy, position.z * depthScale));
    surfaceNormal = rotate(normalize(vec3(normal.xy, normal.z / depthScale)));
    bandTone = band;
    gl_Position = vec4(p.x * viewScale / aspect, p.y * viewScale, -0.7 * p.z, 1.0);
  }
`;

const fragmentSource = `
  precision mediump float;
  uniform vec3 color;
  uniform int layer;
  varying vec3 surfaceNormal;
  varying float bandTone;
  void main() {
    vec3 n = normalize(surfaceNormal);
    vec3 light = normalize(vec3(-0.45, 0.63, 0.9));
    float diffuse = max(dot(n, light), 0.0);
    float reflection = pow(max(dot(n, normalize(light + vec3(0.0,0.0,1.0))), 0.0), 22.0);
    if (layer == 1) {
      vec3 pigment = bandTone < 0.09 ? vec3(0.40,0.95,1.0)
        : bandTone < 0.28 ? vec3(0.93,0.98,1.0)
        : bandTone < 0.50 ? vec3(1.0,0.72,0.27)
        : bandTone < 0.74 ? vec3(1.0,0.38,0.47) : vec3(0.50,0.94,0.64);
      gl_FragColor = vec4(pigment * (0.84 + 0.16 * diffuse), 1.0);
      return;
    }
    float rim = pow(1.0 - abs(n.z), 2.35);
    float bandValue = pow(clamp(bandTone,0.0,1.0), 0.86);
    vec3 bands = mix(color * 0.38, color, bandValue);
    vec3 shaded = bands * (0.53 + 0.47 * diffuse) + vec3(0.20 * reflection + 0.31 * rim);
    float alpha = layer == 2 ? 0.11 + 0.33 * rim : 0.17 + 0.19 * bandValue + 0.55 * rim;
    gl_FragColor = vec4(shaded, alpha);
  }
`;

function unpack(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

function createViewer(canvas) {
  const gl = canvas.getContext('webgl', {alpha: true, antialias: true});
  if (!gl) return null;
  function shader(kind, source) {
    const result = gl.createShader(kind);
    gl.shaderSource(result, source);
    gl.compileShader(result);
    if (!gl.getShaderParameter(result, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(result));
    return result;
  }

  const program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, vertexSource));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const body = {vertex: gl.createBuffer(), index: gl.createBuffer(), count: 0};
  const dna = {vertex: gl.createBuffer(), index: gl.createBuffer(), count: 0};
  const uniforms = Object.fromEntries(
    ['angles', 'depthScale', 'viewScale', 'aspect', 'color', 'layer'].map(name => [name, gl.getUniformLocation(program, name)])
  );
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 0);
  let bounds = [0, 0];

  function upload(target, mesh) {
    const positions = new Float32Array(unpack(mesh.vertices));
    const triangles = new Uint16Array(unpack(mesh.triangles));
    gl.bindBuffer(gl.ARRAY_BUFFER, target.vertex);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, target.index);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, triangles, gl.STATIC_DRAW);
    target.count = triangles.length;
    if (target === body) {
      bounds = [0, 0];
      for (let i = 0; i < positions.length; i += 7) {
        bounds[0] = Math.max(bounds[0], Math.hypot(positions[i], positions[i + 1]));
        bounds[1] = Math.max(bounds[1], Math.abs(positions[i + 2]));
      }
    }
  }

  function drawMesh(target, layer) {
    gl.bindBuffer(gl.ARRAY_BUFFER, target.vertex);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, target.index);
    for (const [name, count, offset] of [['position', 3, 0], ['normal', 3, 12], ['band', 1, 24]]) {
      const location = gl.getAttribLocation(program, name);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, count, gl.FLOAT, false, 28, offset);
    }
    gl.uniform1i(uniforms.layer, layer);
    gl.drawElements(gl.TRIANGLES, target.count, gl.UNSIGNED_SHORT, 0);
  }

  return {
    radius(depthScale) { return Math.hypot(bounds[0], bounds[1] * depthScale); },
    load(item) {
      upload(body, item.mesh);
      upload(dna, item.dna);
    },
    draw(yaw, pitch, depthScale, zoomScale, pairRadius, color, showDna) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(canvas.clientWidth * dpr));
      const height = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      gl.viewport(0, 0, width, height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform2f(uniforms.angles, yaw, pitch);
      gl.uniform1f(uniforms.depthScale, depthScale);
      const fit = Math.min(1.64, 0.91 * Math.min(1, width / height) / Math.max(pairRadius, 0.01));
      gl.uniform1f(uniforms.viewScale, fit * zoomScale);
      gl.uniform1f(uniforms.aspect, width / height);
      gl.uniform3fv(uniforms.color, color);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.FRONT);
      gl.depthMask(false);
      drawMesh(body, 2);
      gl.depthMask(true);
      if (showDna) {
        gl.disable(gl.CULL_FACE);
        drawMesh(dna, 1);
        gl.enable(gl.CULL_FACE);
      }
      gl.cullFace(gl.BACK);
      drawMesh(body, 0);
    },
  };
}

const canvases = [get('left-canvas'), get('right-canvas')];
const viewers = canvases.map(canvas => {
  try { return createViewer(canvas); } catch (error) { console.warn('WebGL viewer unavailable', error); return null; }
});
const canRotate = viewers.every(Boolean);
const startAngles = [-0.43, 0.19];
const state = {mode: 't922', number: '9', sample: 0, yaw: startAngles[0], pitch: startAngles[1], spinning: false, showDna: true};
let animation = null;
let lastTime = null;
let drag = null;

function render() {
  if (!canRotate) return;
  const left = [0.42, 0.68, 1.0];
  const right = state.mode === 't922' ? [0.62, 0.55, 1.0] : left;
  const depthScale = Number(depth.value) / 100;
  const pairRadius = Math.max(...viewers.map(viewer => viewer.radius(depthScale)));
  viewers.forEach((viewer, index) => viewer.draw(
    state.yaw, state.pitch, depthScale, Number(zoom.value) / 100, pairRadius, index ? right : left, state.showDna
  ));
}

function animate(time) {
  if (lastTime !== null) state.yaw += Math.min(time - lastTime, 36) * 0.0007;
  lastTime = time;
  render();
  animation = requestAnimationFrame(animate);
}

function spin(enabled) {
  state.spinning = enabled && canRotate;
  get('spin').setAttribute('aria-pressed', String(state.spinning));
  if (animation !== null) cancelAnimationFrame(animation);
  animation = null;
  lastTime = null;
  if (state.spinning) animation = requestAnimationFrame(animate);
}

function updateSpecimens() {
  const usingTvg = state.mode === 'tvg';
  const samples = data.tvg[state.number];
  const selectedSample = samples[state.sample];
  const pair = usingTvg ? selectedSample.pair : data.t922[state.number];

  modelButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.mode === state.mode)));
  numberButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.number === state.number)));
  sample.hidden = !usingTvg;
  if (usingTvg) {
    sample.replaceChildren(...samples.map((item, index) => new Option(`표본 ${index + 1} · ${item.source}`, index)));
    sample.value = String(state.sample);
  }

  get('source-picture').hidden = usingTvg;
  get('frame').dataset.number = state.number;
  get('source-note').textContent = usingTvg
    ? `TVG 정상 표본 ${state.sample + 1} · ${selectedSample.source}`
    : `T922_CML.jpg · ${state.number}번 쌍`;
  if (data.review) {
    const item = data.review[state.number];
    get('source-note').textContent = item.note;
    document.querySelectorAll('.candidate-box').forEach(button => {
      button.setAttribute('aria-pressed', String(button.value === state.number));
    });
    get('exchange-title').textContent = `der(${state.number}) 전좌 모식도`;
    get('exchange-bar').dataset.number = state.number;
    get('exchange-base').textContent = `${state.number}번`;
    get('exchange-tip').textContent = state.number === '9' ? '22번에서 온 구간' : '9번에서 온 구간';
  }
  get('scores').hidden = usingTvg || Boolean(data.review);
  if (!usingTvg && !data.review) {
    get('normal-score').textContent = data.scores[state.number].normal.toFixed(4);
    get('derivative-score').textContent = data.scores[state.number].derivative.toFixed(4);
  }

  pair.forEach((item, index) => {
    const side = index ? 'right' : 'left';
    get(`${side}-title`).textContent = item.label;
    get(`${side}-caption`).textContent = item.label;
    get(`${side}-image`).src = item.image;
    get(`${side}-image`).alt = `${item.label} 원본 조각`;
    canvases[index].setAttribute('aria-label', `${item.label} 3D 모형. 방향키로 회전`);
    if (canRotate) viewers[index].load(item);
    else {
      get(`${side}-fallback`).src = item.image;
      get(`${side}-fallback`).alt = `${item.label} 원본 조각`;
    }
  });
  get('status').textContent = `${usingTvg ? 'TVG 정상' : 'T922'} ${state.number}번 조각 비교`;
  render();
}

function rotate(yaw, pitch) {
  state.yaw += yaw;
  state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + pitch));
  render();
}

modelButtons.forEach(button => button.addEventListener('click', () => {
  state.mode = button.dataset.mode;
  state.sample = 0;
  updateSpecimens();
}));
numberButtons.forEach(button => button.addEventListener('click', () => {
  state.number = button.dataset.number;
  state.sample = 0;
  updateSpecimens();
}));
sample.addEventListener('change', () => { state.sample = Number(sample.value); updateSpecimens(); });
get('front').addEventListener('click', () => { spin(false); state.yaw = 0; state.pitch = 0; render(); });
get('spin').addEventListener('click', () => spin(!state.spinning));
get('dna').addEventListener('click', () => {
  state.showDna = !state.showDna;
  get('dna').setAttribute('aria-pressed', String(state.showDna));
  render();
});
get('reset').addEventListener('click', () => {
  spin(false);
  [state.yaw, state.pitch] = startAngles;
  depth.value = '100';
  zoom.value = '100';
  state.showDna = true;
  get('dna').setAttribute('aria-pressed', 'true');
  render();
});
depth.addEventListener('input', render);
zoom.addEventListener('input', render);

for (const canvas of canvases) {
  if (!canRotate) { canvas.hidden = true; continue; }
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || drag) return;
    spin(false);
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (drag?.id !== event.pointerId) return;
    rotate((event.clientX - drag.x) * 0.012, (event.clientY - drag.y) * 0.012);
    drag.x = event.clientX;
    drag.y = event.clientY;
  });
  canvas.addEventListener('lostpointercapture', () => { drag = null; });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    const next = Number(zoom.value) - Math.sign(event.deltaY) * 7;
    zoom.value = String(Math.max(Number(zoom.min), Math.min(Number(zoom.max), next)));
    render();
  }, {passive: false});
  canvas.addEventListener('keydown', event => {
    const steps = {ArrowLeft: [-.13, 0], ArrowRight: [.13, 0], ArrowUp: [0, -.13], ArrowDown: [0, .13]};
    if (!Object.hasOwn(steps, event.key)) return;
    event.preventDefault();
    spin(false);
    rotate(...steps[event.key]);
  });
}

if (canRotate) {
  const resize = new ResizeObserver(render);
  canvases.forEach(canvas => resize.observe(canvas));
} else {
  for (const side of ['left', 'right']) get(`${side}-fallback`).hidden = false;
  for (const id of ['front', 'spin', 'dna', 'reset', 'depth', 'zoom']) get(id).disabled = true;
  get('view-error').hidden = false;
}

get('original').src = data.original;
if (!data.measurements) updateSpecimens();
