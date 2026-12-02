export async function ensureSession(api) {
 const state=await api('/session');
 if(!state.remote||state.authenticated)return;
 const dialog=document.createElement('dialog');dialog.className='vision-dialog';
 dialog.innerHTML='<form><p class="eyebrow">CANOPY ATLAS</p><h2>Open your drawing workspace</h2><p>Enter the workspace password to upload and review drawings.</p><label for="workspace-password">Workspace password</label><input id="workspace-password" type="password" autocomplete="current-password" required style="width:100%;padding:12px;border:1px solid #b1c7bc;border-radius:8px"><p class="login-error" role="alert"></p><div class="vision-actions"><button class="button primary" type="submit">Open workspace</button></div></form>';
 document.body.append(dialog);dialog.addEventListener('cancel',e=>e.preventDefault());dialog.showModal();
 return new Promise(resolve=>{
  dialog.querySelector('form').onsubmit=async event=>{
   event.preventDefault();const button=dialog.querySelector('button');button.disabled=true;
   try{await api('/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({password:dialog.querySelector('input').value})});dialog.close();dialog.remove();resolve();}
   catch(error){dialog.querySelector('.login-error').textContent=error.message;button.disabled=false;}
  };
 });
}
