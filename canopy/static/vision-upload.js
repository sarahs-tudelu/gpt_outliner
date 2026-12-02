// Vision is optional for Atlas uploads; the catalog is needed only after opting in.
export async function chooseVision(file, request) {
 const dialog=document.createElement('dialog'); dialog.className='vision-dialog';
 dialog.innerHTML='<form method="dialog"><p class="eyebrow">NEW DRAWING SET</p><h2>Start your takeoff</h2><p class="vision-file"></p><label for="vision-model">Processing</label><select id="vision-model"><option value="none" selected>Sol takeoff (default)</option><option value="auto_latest">Sol takeoff + YOLO vision — VECTRIM defaults</option></select><p class="vision-help"></p><p>Takeoff starts automatically after upload. Canopy Atlas reads the source drawings, connects the views, and measures each canopy.</p><div class="vision-actions"><button class="button subtle" value="cancel">Cancel</button><button class="button primary" value="upload">Upload and start takeoff</button></div></form>';
 document.body.append(dialog); dialog.querySelector('.vision-file').textContent=file.name;
 const select=dialog.querySelector('select'), submit=dialog.querySelector('[value="upload"]'), help=dialog.querySelector('.vision-help');
 const defaultHelp='Sol reads the drawings directly. Add YOLO vision only when you want candidate detection before the takeoff.';
 let available=false, loading=false, note='';
 const update=()=>{
  submit.disabled=select.value!=='none'&&!available;
  help.textContent=select.value==='none'?defaultHelp:(loading?'Loading optional VECTRIM model choices…':note);
 };
 select.onchange=async()=>{
  if(select.value==='none'||available||loading){update();return;}
  loading=true;update();
  try {
   const catalog=await request('/vision/models');
   for(const [family,label] of [['elevation_v2','Elevation checkpoints'],['plan_v1','Plan checkpoints']]){
    const group=document.createElement('optgroup');group.label=label;
    for(const model of catalog.checkpoints.filter(m=>m.family===family)) {const option=document.createElement('option');option.value=model.key;option.textContent=(model.name||model.run_name||model.key)+(model.requires_review?' · review candidate':'');group.append(option)}
    select.append(group);
   }
   available=true;note=catalog.note;
  } catch(error){note=error.message+' Sol takeoff is still available.'}
  finally{loading=false;update();}
 };
 update();
 const selected=new Promise(resolve=>dialog.addEventListener('close',()=>{const value=select.value;resolve(dialog.returnValue==='upload'?{vision_enabled:value!=='none',model_ref:value==='none'?'auto_latest':value}:null);dialog.remove();},{once:true}));
 dialog.showModal();
 return selected;
}
