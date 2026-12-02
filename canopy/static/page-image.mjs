// A failed image request must not leave the drawing permanently blank.
export class PageImage {
  constructor(image, onState) {
    this.image=image;this.onState=onState;this.key=null;this.version=0;this.objectUrl=null;
  }
  show(key,url,force=false) {
    if(this.key===key&&!force)return;
    this.key=key;this.url=url;
    this.controller?.abort();clearTimeout(this.timer);
    this.controller=new AbortController();
    const version=++this.version;
    this.load(version,0);
  }
  retry(){if(this.key)this.show(this.key,this.url,true);}
  async load(version,attempt) {
    this.onState('loading');
    try {
      const response=await fetch(this.url,{signal:this.controller.signal,cache:'no-store'});
      if(!response.ok)throw new Error('Page request failed');
      const blob=await response.blob();
      if(version!==this.version)return;
      const url=URL.createObjectURL(blob);
      if(this.objectUrl)URL.revokeObjectURL(this.objectUrl);
      this.objectUrl=url;this.image.src=url;
      await this.image.decode();
      if(version===this.version)this.onState('ready');
    } catch(error) {
      if(version!==this.version||error.name==='AbortError')return;
      this.onState('error');
      if(attempt<2)this.timer=setTimeout(()=>{if(version===this.version)this.load(version,attempt+1)},3000);
    }
  }
}
