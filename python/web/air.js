// AIR always receives normalized source coordinates. Mirroring is display-only.
const airTools = {
  off: '',
  hands: 'Show one or two hands to see landmarks and handedness.',
  select: 'Pinch and hold, drag diagonally, then separate thumb and index to track. Open your palm to cancel.',
  draw: 'Pinch to draw. Separate thumb and index to keep a stroke. Open your palm to discard it.',
  scale: 'Pinch with both hands. Move the two corners, then release both pinches to track. Open a palm to cancel.'
};
function airHint() { text('airHint',airTools[$('airMode').value] || ''); }
$('airMode').addEventListener('change',airHint);
$('mirror').onchange = () => {
  if (roiDrawing) setRoiDrawing(false);
  screenBox.classList.toggle('mirrored',$('mirror').checked);
  if (ready && current) drawMarks(current);
};
$('clearInk').onclick = () => action($('clearInk'), () => request('/api/control',{air_clear:true}));
const bones = [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[17,0]];
function drawAir(air,overlays) {
  const canvas = $('airCanvas'), ctx = canvas.getContext('2d');
  const {width:w,height:h} = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const px = Math.round(w*dpr), py = Math.round(h*dpr);
  if (canvas.width !== px || canvas.height !== py) { canvas.width = px; canvas.height = py; }
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  text('airState',air?.status || 'Off');
  $('clearInk').hidden = air?.mode !== 'draw';
  if (!air || !w || !h) return;
  const mirror = $('mirror').checked;
  const map = ([x,y]) => [(mirror ? 1-x : x)*w, y*h];
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.shadowBlur = 3; ctx.shadowColor = '#0009';
  function line(points,color,size) {
    if (!points?.length) return;
    ctx.strokeStyle = color; ctx.lineWidth = size; ctx.beginPath();
    points.forEach((p,i) => i ? ctx.lineTo(...map(p)) : ctx.moveTo(...map(p)));
    ctx.stroke();
  }
  function dot(point, radius, color) {
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(...map(point),radius,0,Math.PI*2);ctx.fill();
  }
  for (const stroke of air.ink || []) line(stroke,'#90eaff',4);
  line(air.stroke,'#c0f76e',4);
  if (overlays) for (const hand of air.hands) {
    const color = hand.side === 'Left' ? '#e1baff' : '#8ee4ff';
    for (const chain of bones) line(chain.map(i=>hand.points[i]),color,1.8);
    hand.points.forEach((p,i) => dot(p,i%4===0 ? 3.2 : 2.1,'#fff'));
    const [x,y] = map(hand.points[0]);
    ctx.font = '600 12px system-ui';ctx.fillStyle = color;
    ctx.fillText(hand.side, Math.max(4,Math.min(w-40,x)),Math.max(16,Math.min(h-6,y+18)));
  }
  if (air.box) {
    const [x,y,bw,bh] = air.box;
    const left = (mirror ? 1-x-bw : x)*w;
    ctx.fillStyle='#8ee4ff22';ctx.fillRect(left,y*h,bw*w,bh*h);
    ctx.strokeStyle='#8ee4ff';ctx.lineWidth=2;ctx.strokeRect(left,y*h,bw*w,bh*h);
  }
  for (const tip of air.tips || []) {
    dot(tip,10,'#101416ba');dot(tip,6,air.box || air.stroke ? '#c0f76e' : '#8ee4ff');
  }
}
