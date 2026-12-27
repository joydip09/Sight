$('pinNote').onclick = () => action($('pinNote'), async () => {
  const note = $('anchorText').value.trim();
  if (!note) throw new Error('Enter a note first.');
  if (!current?.meta.boxes.some(b => b.source === 'omni' && b.selected)) throw new Error('Select an OMNI object first.');
  await request('/api/control', {anchor_text: note});
});
function drawSpatial(data, width, height) {
  if (!data) return;
  text('spatialStatus', Object.values(data.errors || {}).join(' · '));
  const canvas = document.createElement('canvas');
  canvas.width = width; canvas.height = height;
  canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none';
  const c = canvas.getContext('2d'), mirror = $('mirror').checked;
  const point = p => [(mirror ? 1-p[0] : p[0])*width, p[1]*height];
  if (data.cloud) {
    c.fillStyle = 'rgba(2,10,22,.88)'; c.fillRect(0,0,width,height);
    for (let y=0; y<data.cloud.length; y++) for (let x=0; x<data.cloud[y].length; x++) {
      const z=data.cloud[y][x]/255, px=(mirror ? 63-x : x)/63;
      const perspective=0.65+z*0.35;
      const xx=width*(.5+(px-.5)*perspective), yy=height*(.5+(y/47-.5)*perspective);
      c.fillStyle=`hsl(${200-z*160} 90% ${35+z*40}%)`; c.fillRect(xx,yy,2.5,2.5);
    }
  }
  const pose = data.pose || [];
  c.lineWidth = 2; c.strokeStyle = '#7ee8ed';
  for (const [a,b] of [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28]]) {
    if (!pose[a] || !pose[b] || pose[a][3]<.5 || pose[b][3]<.5) continue;
    const p=point(pose[a]),q=point(pose[b]); c.beginPath(); c.moveTo(...p); c.lineTo(...q); c.stroke();
  }
  c.fillStyle='#b8f9f0';
  for (const p of pose) if (p[3] >= .5) {const [x,y]=point(p);c.beginPath();c.arc(x,y,3,0,7);c.fill();}
  c.fillStyle='#f6a9e9';
  for (const p of data.mesh || []) {const [x,y]=point(p);c.fillRect(x-1,y-1,2,2);}
  marks.append(canvas);
  draw3D(data, current?.meta.air, width, height);
  if (data.anchor) {
    const [x,y,w] = data.anchor.bbox;
    const note = document.createElement('div'); note.className='tag';
    note.style.left = `${100*(mirror ? width-x-w : x)/width}%`;
    note.style.top = `${100*y/height}%`;
    note.style.setProperty('--mark','#a9f6f2');
    note.textContent = data.anchor.text; marks.append(note);
  }
}
