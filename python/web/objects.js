let selectedObject = null;
function updateTools() {
  $('queryField').hidden = $('omniMode').value !== 'text';
  $('useExample').hidden = $('omniMode').value !== 'example';
  $('splitField').hidden = $('spectre').value === 'normal';
  $('coverage').value = `${$('split').value}%`;
}
for (const id of ['omniMode','spectre','split']) $(id).addEventListener('input',updateTools);
$('omniQuery').onkeydown = e => { if (e.key === 'Enter') $('applyLive').click(); };
$('useExample').onclick = () => action($('useExample'), async () => {
  if (!current?.meta.boxes.some(b => b.source==='roi' && b.status!=='LOST')) throw new Error('Select an ROI on the preview first.');
  await request('/api/control',{...readLiveControls(),new_example:true});
  liveControlsDirty=false;
});
function bindObject(outline,tag,box) {
  for (const element of [outline,tag]) {
    element.classList.add('pickable');
    element.title='Select '+box.label;
    // The next frame replaces these elements, so do not wait for pointerup.
    element.onpointerdown = e => {
      if (roiDrawing || !e.isPrimary || e.button!==0) return;
      e.preventDefault();
      request('/api/control',{object_id:box.id}).catch(e=>showMessage(e.message,true));
    };
  }
}
function objectStatus(meta) {
  const objects=meta?.boxes.filter(b=>b.source==='omni') || [];
  const id=meta?.object_id || null;
  const picked=objects.find(b=>b.id===id);
  if (selectedObject!==id) {
    selectedObject=id;
    $('alias').value=picked?.alias || '';
  }
  $('objectEditor').hidden=!id;
  text('chosen',id ? `${picked?.label || 'Reacquiring'} · ${id}` : '');
  const wantsMask=meta?.spectre==='masks' && !['text','example'].includes(meta.omni_mode);
  const status=!meta || meta.omni_mode==='off' ? '' : meta.modules.omni.provider==='loading' ? 'Loading detector…' : `${objects.length} found · Click a box or pinch in place`;
  text('omniStatus',meta?.omni_error || (wantsMask ? 'Masks require text or visual search.' : status));
}
$('renameObject').onclick=()=>action($('renameObject'),async()=>{
  if (!selectedObject) throw new Error('Select an object first.');
  await request('/api/control',{object_id:selectedObject, object_label:$('alias').value.trim()});
});
$('alias').onkeydown=e=>{if(e.key==='Enter') $('renameObject').click();};
$('unpick').onclick=()=>action($('unpick'),()=>request('/api/control',{object_id:'none'}));
