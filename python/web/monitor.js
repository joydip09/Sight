// Camera pixels and browser-native graphics share a single fitted rectangle.
const stage = $('stage'), screenBox = $('screen'), marks = $('marks');
let session = null, current = null, ready = false, running = false;
const text = (id, value) => { if ($(id).textContent !== value) $(id).textContent = value; };
function syncFeatures() {
  const profile = $('liveMode').value;
  $('faceEnabled').checked = profile !== 'monitor';
  const smoking = profile === 'smoking' && $('smokingEnabled').checked;
  $('smokingEnabled').checked = smoking;
  $('cueOptions').hidden = !smoking;
  $('resetSmoking').hidden = !smoking;
}
$('liveMode').onchange = () => {
  $('smokingEnabled').checked = $('liveMode').value === 'smoking';
  syncFeatures();
};
$('faceEnabled').onchange = () => {
  $('liveMode').value = $('faceEnabled').checked ? 'face' : 'monitor';
  liveControlsDirty = true;
  syncFeatures();
};
$('smokingEnabled').onchange = () => {
  // Cues require face context, but face tracking never requires cues.
  $('liveMode').value = $('smokingEnabled').checked ? 'smoking' : 'face';
  syncFeatures();
};
function telemetry(meta) {
  const list = $('moduleList');
  list.replaceChildren();
  const lines = [];
  for (const [name, lane] of Object.entries(meta.modules)) {
    const row = document.createElement('div');
    const label = document.createElement('b');
    label.textContent = ['roi','air'].includes(name) ? name.toUpperCase() : name;
    const provider = lane.provider.replace('ExecutionProvider','');
    row.append(label, document.createTextNode(provider + (lane.ms ? ` · ${lane.ms.toFixed(1)} ms` : '')));
    list.append(row);
    if (lane.reason && provider !== 'off') {
      const reason = document.createElement('small');
      reason.textContent = lane.reason;
      list.append(reason);
    }
    lines.push(`${name}: ${lane.provider} · interval ${lane.interval} · pending ${lane.pending} · expired ${lane.expired} · busy skips ${lane.skipped} ${lane.reason}`);
  }
  const r = meta.resources;
  text('memory',`RAM ${r.rss_mib ?? '—'} MiB · GPU ${r.gpu_mib == null ? 'n/a' : `${r.gpu_mib}/${r.gpu_total_mib} MiB`}`);
  text('evidence',[`Frame ${meta.frame_id} · ${meta.age_ms} ms`,...lines,...meta.details].join('\n'));
}
function showThreshold() {
  $('threshold').value = `${Math.round($('liveSmokingConfidence').value * 100)}%`;
}
$('liveSmokingConfidence').oninput = showThreshold;
function panel(setup) {
  $('setup').hidden = !setup;
  $('live').hidden = setup;
  $('setupTab').setAttribute('aria-pressed', String(setup));
  $('liveTab').setAttribute('aria-pressed', String(!setup));
}
$('setupTab').onclick = () => panel(true);
$('liveTab').onclick = () => panel(false);
const viewer = document.querySelector('.viewer');
$('expand').onclick = async () => {
  if (document.fullscreenElement) return document.exitFullscreen();
  if (viewer.classList.contains('expanded')) {
    viewer.classList.remove('expanded');
    return fitScreen();
  }
  try { await viewer.requestFullscreen(); }
  catch { viewer.classList.add('expanded'); fitScreen(); }
};
document.addEventListener('fullscreenchange', fitScreen);
window.addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (roiDrawing) setRoiDrawing(false);
  else { viewer.classList.remove('expanded'); fitScreen(); }
});
function fitScreen() {
  if (!current) return;
  const {width, height} = current;
  const scale = Math.min(stage.clientWidth / width, stage.clientHeight / height);
  screenBox.style.width = `${width * scale}px`;
  screenBox.style.height = `${height * scale}px`;
  resizePreviewCanvas();
  drawMarks(current);
}
new ResizeObserver(fitScreen).observe(stage);
function drawMarks({width, height, meta}) {
  marks.replaceChildren();
  drawAir(meta.air, meta.overlays);
  drawSpatial(meta.spatial, width, height);
  if (!meta.overlays) return;
  function part(className, x, y, color) {
    const node = document.createElement('div');
    node.className = className;
    node.style.left = `${100*x/width}%`;
    node.style.top = `${100*y/height}%`;
    if (color) node.style.setProperty('--mark', color);
    marks.append(node);
    return node;
  }
  part('cross', width/2, height/2);
  const tags = [];
  for (const box of meta.boxes) {
    const [sourceX,y,w,h] = box.bbox;
    const x = $('mirror').checked ? width-sourceX-w : sourceX;
    const roi = box.source === 'roi';
    const color = box.status === 'LOST' ? '#ff8787' : box.selected ? '#c0f76e' : roi ? '#83dcff' : box.label === 'face' ? '#f5f9ff' : '#ffc46a';
    const classes = (box.selected ? ' selected' : '') + (roi ? ' roi' : '');
    const outline = part('box'+classes, x, y, color);
    outline.style.width = `${100*w/width}%`;
    outline.style.height = `${100*h/height}%`;
    part('cross', x+w/2, y+h/2, color);
    const tag = part('tag'+classes, x, y, color);
    if (box.source === 'omni') bindObject(outline,tag,box);
    tag.textContent = roi ? `${box.id} · ${box.status}` : `${box.alias || box.label.replaceAll('_',' ').toUpperCase()} ${box.id} · ${box.confidence.toFixed(2)}`;
    tags.push(tag);
  }
  // Clamp in CSS pixels, not camera pixels. Stack colliding labels if there is room.
  const area = marks.getBoundingClientRect();
  const rects = tags.map(tag => tag.getBoundingClientRect());
  const placed = [];
  tags.forEach((tag,i) => {
    const r = rects[i], x = Math.max(0,Math.min(r.left-area.left, area.width-r.width));
    let y = r.top-area.top-r.height-3;
    if (y < 0) y += r.height+6;
    for (let n=0;n<i;n++) {
      if (!placed.some(p => x<p.right && x+r.width>p.x && y<p.bottom && y+r.height>p.y)) break;
      y += r.height+2;
    }
    y = Math.max(0, Math.min(area.height-r.height,y));
    placed.push({x,y,right:x+r.width,bottom:y+r.height});
    tag.style.left = `${x}px`; tag.style.top = `${y}px`;
  });
}
function availability(live) {
  ready = live;
  document.body.classList.toggle('online', live);
  document.body.classList.toggle('busy', running && !live);
  $('empty').hidden = live;
  $('previewImage').hidden = !live;
  document.querySelectorAll('[data-frame]').forEach(b => b.disabled = !live);
  if (!live) {
    drawAir(null, false);
    objectStatus(null);
    text('moduleList',running ? 'Waiting for frames' : 'Camera stopped');
    text('memory',''); text('cameraStats','');
    if (roiDrawing) setRoiDrawing(false);
    marks.replaceChildren();
    $('flag').hidden = true;
    for (const id of ['resolution','tracking','evidence']) text(id,'');
    text('modeTag','Standby'); text('faces','—');
  }
}
function disconnect() {
  session?.controller.abort(); session = current = null;
  viewer.classList.remove('expanded');
  $('previewImage').removeAttribute('src');
  availability(false);
}
function display(image,meta) {
  const width = image.naturalWidth, height = image.naturalHeight;
  const resize = !current || current.width !== width || current.height !== height;
  current = {width,height,meta};
  objectStatus(meta);
  if (meta.timeline?.error || meta.timeline?.dropped) {
    $('timelineStatus').textContent = meta.timeline.error || `Timeline dropped ${meta.timeline.dropped} event(s)`;
  }
  image.id = 'previewImage'; image.alt = 'Live camera';
  $('previewImage').replaceWith(image);
  if (!ready) availability(true);
  if (resize) fitScreen(); else drawMarks(current);
  text('resolution',`${width} × ${height}`);
  const loading = meta.modules.smoking?.provider === 'loading';
  text('state','Live'); text('modeTag',loading ? 'Loading model' : meta.state); text('faces',String(meta.faces));
  const selected = meta.boxes.find(b => b.selected);
  text('tracking',selected ? `Target: ${selected.label === 'roi' ? selected.id : selected.label+' '+selected.id}` : 'No target');
  $('flag').hidden = !meta.flag;
  if (resize || !display.next || performance.now() >= display.next) {
    telemetry(meta);
    display.next = performance.now() + 350;
  }
}
async function streamFrames(url,signal) {
  let after = 0;
  const decoder = new TextDecoder();
  while (!signal.aborted) {
    try {
      const response = await fetch(new URL(`/frame?after=${after}`,url),{signal,cache:'no-store'});
      if (!response.ok) throw new Error('Preview unavailable');
      if (response.status === 204) { if (!signal.aborted) waiting(); continue; }
      const data = new Uint8Array(await response.arrayBuffer());
      if (signal.aborted) return;
      const split = data.indexOf(10);
      const [seq,meta] = JSON.parse(decoder.decode(data.subarray(0,split)));
      after = seq;
      if (meta.waiting) { waiting(); continue; }
      const src = URL.createObjectURL(new Blob([data.subarray(split+1)],{type:'image/jpeg'}));
      try {
        const image = new Image();
        // Background tabs can defer decode() until their next paint.
        await new Promise((resolve,reject) => {
          image.onload = resolve;
          image.onerror = () => reject(new Error('Could not decode camera frame'));
          image.src = src;
        });
        if (!signal.aborted) display(image,meta);
      } finally { URL.revokeObjectURL(src); }
    } catch (error) {
      if (signal.aborted) return;
      waiting(); text('hint',`${error.message}. Reconnecting…`);
      await new Promise(resolve => setTimeout(resolve,700));
    }
  }
}
function waiting() {
  availability(false);
  text('state','Waiting'); text('previewState','Waiting for camera');
  text('hint','Check the camera index and close other camera apps.');
}
function syncMonitor(data) {
  const starting = !running && data.running;
  running = data.running;
  if (starting) panel(false);
  $('start').disabled = running || $('start').hasAttribute('aria-busy');
  $('start').hidden = running; $('stop').hidden = !running;
  $('controls').disabled = !running; $('configInputs').disabled = running;
  text('liveHint',running ? 'Live adjustments last for this session.' : 'Start the camera to adjust live controls.');
  text('setupHint',running ? 'Stop the camera to edit startup settings.' : 'Saved locally when you start the camera.');
  const config = readConfigForm();
  text('source',`Camera ${config.stream.index}`);
  if (!running) {
    liveControlsDirty = false;
    $('airMode').value = 'off'; airHint();
    $('omniMode').value='off'; $('spectre').value='normal'; updateTools();
    $('liveMode').value = config.mode;
    $('smokingEnabled').checked = config.mode === 'smoking';
    syncFeatures();
    $('liveSmokingConfidence').value = config.models.smoking_confidence;
    showThreshold();
  }
  if (session?.url !== (data.preview_url || undefined)) {
    disconnect();
    if (data.preview_url) {
      session = {url:data.preview_url,controller:new AbortController()};
      streamFrames(session.url,session.controller.signal);
    }
  }
  if (!running || !data.preview_url) {
    availability(false);
    text('state',running ? 'Starting' : 'Standby');
    text('previewState',running ? 'Starting camera' : 'Camera is off');
    text('hint',running ? 'Preparing detectors and opening the webcam…' : 'Start the camera to see live detections.');
  }
  const p = data.performance;
  if (ready && current.meta.requested) {
    const [w,h,f] = current.meta.requested;
    text('cameraStats',`Requested ${w} × ${h} at ${f} fps · Measured ${current.width} × ${current.height} at ${p.capture_fps || '—'} fps`);
  }
  for (const key of ['capture_fps','processing_fps','frame_age_ms','processing_ms','dropped_frames']) {
    const unit = key.endsWith('fps') ? ' fps' : key.endsWith('ms') ? ' ms' : '';
    text(key,ready && p[key] != null ? (unit ? Number(p[key]).toFixed(1) : p[key])+unit : '—');
  }
  text('health',running ? `PID ${data.pid} · Invalid frames ${p.invalid_frames ?? '—'} · Reconnects ${p.reconnects ?? '—'}` : 'Camera stopped');
}
