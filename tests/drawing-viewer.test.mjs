import test from 'node:test';
import assert from 'node:assert/strict';
import {DrawingViewer, fitTransform, zoomTransform, boundedTransform, systemColor} from '../canopy/static/drawing-viewer.mjs';

const close = (a, b) => assert.ok(Math.abs(a-b) < 1e-8, `${a} != ${b}`);

test('Fit shows the entire portrait or landscape sheet without stretching', () => {
  for (const page of [{width:792,height:612},{width:612,height:792}]) {
    const view={width:650,height:400}, t=fitTransform(page,view);
    assert.ok(page.width*t.scale<=view.width-48);
    assert.ok(page.height*t.scale<=view.height-48);
    close(t.x*2+page.width*t.scale,view.width);
    close(t.y*2+page.height*t.scale,view.height);
  }
});

test('Zoom keeps the exact PDF point under the pointer fixed', () => {
  const original={x:-126,y:52,scale:1.7}, pointer={x:284,y:137};
  const zoomed=zoomTransform(original,4.2,pointer);
  close((pointer.x-original.x)/original.scale,(pointer.x-zoomed.x)/zoomed.scale);
  close((pointer.y-original.y)/original.scale,(pointer.y-zoomed.y)/zoomed.scale);
  const back=zoomTransform(zoomed,original.scale,pointer);
  close(back.x,original.x);close(back.y,original.y);
});

test('Panning cannot lose the whole sheet beyond the viewport', () => {
  const page={width:800,height:600}, view={width:600,height:400};
  const t=boundedTransform({x:-10000,y:10000,scale:4},page,view);
  assert.ok(t.x+page.width*t.scale>=64);
  assert.ok(t.y<=view.height-64);
});

function controller() {
  const captures=new Set(),classes=new Set();
  const viewport={clientWidth:800,clientHeight:600,style:{},addEventListener(){},
    classList:{add(c){classes.add(c)},remove(c){classes.delete(c)}},
    getBoundingClientRect(){return {left:0,top:0}},focus(){},
    setPointerCapture(id){captures.add(id)},hasPointerCapture(id){return captures.has(id)},releasePointerCapture(id){captures.delete(id)}};
  globalThis.ResizeObserver=class {observe(){}};
  const picked=[], drawing={style:{}};
  const viewer=new DrawingViewer(viewport,drawing,{onPick:data=>picked.push(data)});
  viewer.setPage('page1',800,600);
  const target={closest(selector){return selector==='[data-system]'?{dataset:{system:'C-02'}}:selector==='[data-measurement]'?{dataset:{measurement:'1'}}:null}};
  const event=(id,x,y)=>({pointerId:id,clientX:x,clientY:y,button:0,target,preventDefault(){}});
  return {viewer,viewport,drawing,picked,event};
}

test('Dragging a measurement pans without accidentally selecting it', () => {
  const {viewer,picked,event}=controller();
  const before={...viewer.transform};
  viewer.pointerDown(event(1,200,200));viewer.pointerMove(event(1,260,230));viewer.pointerEnd(event(1,260,230));
  close(viewer.transform.x,before.x+60);close(viewer.transform.y,before.y+30);
  assert.equal(picked.length,0);
  viewer.pointerDown(event(2,200,200));viewer.pointerEnd(event(2,200,200));
  assert.deepEqual(picked,[{system:'C-02',measurement:'1'}]);
});

test('Touch pinch zooms, and release/cancel does not select a canopy', () => {
  const {viewer,picked,event}=controller();
  const scale=viewer.transform.scale;
  viewer.pointerDown(event(1,300,300));viewer.pointerDown(event(2,400,300));
  viewer.pointerMove(event(2,500,300));
  close(viewer.transform.scale,scale*2);
  viewer.pointerEnd(event(2,500,300));viewer.pointerEnd(event(1,300,300));
  assert.equal(picked.length,0);
  viewer.pointerDown(event(3,200,200));viewer.pointerEnd(event(3,200,200),true);
  assert.equal(picked.length,0);assert.equal(viewer.pointers.size,0);
});

test('Live updates preserve pan/zoom; switching pages fits the new sheet', () => {
  const {viewer,viewport}=controller();
  viewer.zoomBy(3);viewer.pan(-80,25);const before={...viewer.transform};
  viewer.setPage('page1',800,600);assert.deepEqual(viewer.transform,before);
  const oldCenter={x:(400-before.x)/before.scale,y:(300-before.y)/before.scale};
  viewport.clientWidth=600;viewer.resize();
  close((300-viewer.transform.x)/viewer.transform.scale,oldCenter.x);
  close((300-viewer.transform.y)/viewer.transform.scale,oldCenter.y);
  viewer.setPage('page2',600,800);close(viewer.transform.scale,viewer.fitScale);
  assert.equal(viewer.page.width,600);
});

test('Focus canopy centers its actual normalized bounds; fit recovers the sheet', () => {
  const {viewer}=controller();
  viewer.frame({x0:.6,y0:.4,x1:.8,y1:.45});
  close(viewer.transform.x+.7*800*viewer.transform.scale,400);
  close(viewer.transform.y+.425*600*viewer.transform.scale,300);
  assert.ok(viewer.transform.scale>viewer.fitScale);
  viewer.fit();close(viewer.transform.scale,viewer.fitScale);
});

test('System color follows the stable ID even when the list order changes', () => {
  const ids=['C-01','C-02','C-03','C-04','C-05','C-06'];
  const colors=ids.map(systemColor);
  assert.equal(new Set(colors).size,ids.length);
  assert.equal(systemColor('C-02'),colors[1]);
  assert.equal(systemColor('C-1'),systemColor('C-01'));
});
