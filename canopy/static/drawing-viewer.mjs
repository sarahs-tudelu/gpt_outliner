// Coordinates stay in PDF page units. Only this view transform changes on pan/zoom.
export const SYSTEM_COLORS = ['#2563eb', '#db2777', '#059669', '#d97706', '#7c3aed', '#0891b2', '#dc2626', '#4d7c0f', '#c026d3', '#0f766e', '#ea580c', '#4f46e5'];
export function systemColor(id) {
  const number = String(id).match(/(\d+)$/);
  const index = number ? Math.max(0, Number(number[1]) - 1) : [...String(id)].reduce((hash, c) => (hash * 31 + c.charCodeAt(0)) >>> 0, 0);
  return SYSTEM_COLORS[index % SYSTEM_COLORS.length];
}
export function fitTransform(page, viewport, padding = 24) {
  const scale = Math.max(.001, Math.min(Math.max(1, viewport.width - padding * 2) / page.width, Math.max(1, viewport.height - padding * 2) / page.height));
  return {scale, x: (viewport.width - page.width * scale) / 2, y: (viewport.height - page.height * scale) / 2};
}
export function zoomTransform(transform, scale, anchor) {
  const ratio = scale / transform.scale;
  return {scale, x: anchor.x - (anchor.x - transform.x) * ratio, y: anchor.y - (anchor.y - transform.y) * ratio};
}
export function boundedTransform(transform, page, viewport) {
  const width = page.width * transform.scale, height = page.height * transform.scale;
  const visibleX = Math.min(64, width / 2, viewport.width / 2), visibleY = Math.min(64, height / 2, viewport.height / 2);
  return {...transform, x: Math.max(visibleX - width, Math.min(viewport.width - visibleX, transform.x)), y: Math.max(visibleY - height, Math.min(viewport.height - visibleY, transform.y))};
}

export class DrawingViewer {
  constructor(viewport, drawing, {onChange = () => {}, onPick = () => {}} = {}) {
    this.viewport = viewport;
    this.drawing = drawing;
    this.onChange = onChange;
    this.onPick = onPick;
    this.page = null;
    this.key = null;
    this.pointers = new Map();
    this.transform = {x: 0, y: 0, scale: 1};
    this.size = this.readSize();
    viewport.addEventListener('pointerdown', event => this.pointerDown(event));
    viewport.addEventListener('pointermove', event => this.pointerMove(event));
    viewport.addEventListener('pointerup', event => this.pointerEnd(event));
    viewport.addEventListener('pointercancel', event => this.pointerEnd(event, true));
    viewport.addEventListener('lostpointercapture', event => this.pointerEnd(event, true));
    viewport.addEventListener('wheel', event => {
      if (!this.page) return;
      event.preventDefault();
      const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? this.size.height : 1);
      this.zoomBy(Math.exp(-Math.max(-300, Math.min(300, delta)) * (event.ctrlKey ? .008 : .0025)), this.point(event));
    }, {passive: false});
    viewport.addEventListener('dblclick', event => {
      if (!this.page) return;
      event.preventDefault();
      this.zoomBy(event.shiftKey ? .5 : 2, this.point(event));
    });
    viewport.addEventListener('keydown', event => {
      if (!this.page || event.ctrlKey || event.metaKey || event.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(event.target.tagName)) return;
      const actions = {
        '+': () => this.zoomBy(1.25), '=': () => this.zoomBy(1.25), '-': () => this.zoomBy(.8),
        '0': () => this.fit(), f: () => this.fit(), F: () => this.fit(),
        ArrowLeft: () => this.pan(60, 0), ArrowRight: () => this.pan(-60, 0),
        ArrowUp: () => this.pan(0, 60), ArrowDown: () => this.pan(0, -60),
      };
      if (actions[event.key]) {event.preventDefault(); actions[event.key]();}
    });
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(viewport);
  }
  readSize() {return {width: this.viewport.clientWidth, height: this.viewport.clientHeight};}
  point(event) {
    const rect = this.viewport.getBoundingClientRect();
    return {x: event.clientX - rect.left, y: event.clientY - rect.top};
  }
  setPage(key, width, height) {
    if (this.key === key) return;
    this.pointers.clear();
    this.viewport.classList.remove('is-panning');
    this.key = key;
    this.page = {width, height};
    this.drawing.style.width = `${width}px`;
    this.drawing.style.height = `${height}px`;
    this.viewport.classList.add('has-drawing');
    this.fit();
  }
  fit() {
    if (!this.page) return;
    this.size = this.readSize();
    this.fitScale = fitTransform(this.page, this.size).scale;
    this.transform = fitTransform(this.page, this.size);
    this.apply();
  }
  apply() {
    this.transform = boundedTransform(this.transform, this.page, this.size);
    const {x, y, scale} = this.transform;
    this.drawing.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
    this.onChange({zoom: scale / this.fitScale, scale});
  }
  zoomBy(factor, anchor = {x: this.size.width / 2, y: this.size.height / 2}) {
    if (!this.page) return;
    const scale = Math.min(this.fitScale * 16, Math.max(this.fitScale * .25, this.transform.scale * factor));
    this.transform = zoomTransform(this.transform, scale, anchor);
    this.apply();
  }
  pan(x, y) {
    if (!this.page) return;
    this.transform.x += x; this.transform.y += y;
    this.apply();
  }
  frame(bounds) {
    if (!this.page || !bounds) return;
    const width = Math.max(.015, bounds.x1 - bounds.x0) * this.page.width;
    const height = Math.max(.015, bounds.y1 - bounds.y0) * this.page.height;
    const scale = Math.min(this.fitScale * 12, Math.max(this.fitScale, Math.min(Math.max(1, this.size.width - 120) / width, Math.max(1, this.size.height - 120) / height)));
    this.transform = {scale, x: this.size.width / 2 - (bounds.x0 + bounds.x1) / 2 * this.page.width * scale, y: this.size.height / 2 - (bounds.y0 + bounds.y1) / 2 * this.page.height * scale};
    this.apply();
  }
  resize() {
    if (!this.page) return;
    const size = this.readSize();
    if (size.width === this.size.width && size.height === this.size.height) return;
    const zoom = this.transform.scale / this.fitScale;
    const world = {x: (this.size.width / 2 - this.transform.x) / this.transform.scale, y: (this.size.height / 2 - this.transform.y) / this.transform.scale};
    this.size = size;
    if (Math.abs(zoom - 1) < .005) {this.fit(); return;}
    this.fitScale = fitTransform(this.page, size).scale;
    const scale = this.fitScale * zoom;
    this.transform = {scale, x: size.width / 2 - world.x * scale, y: size.height / 2 - world.y * scale};
    this.apply();
  }
  pointerDown(event) {
    if (!this.page || (event.button !== 0 && event.button !== 1)) return;
    event.preventDefault();
    this.viewport.focus({preventScroll: true});
    const point = this.point(event);
    if (!this.pointers.size) {
      this.moved = false; this.multitouch = false;
      const system = event.target.closest('[data-system]');
      this.pick = event.button === 0 && system ? {system: system.dataset.system, measurement: event.target.closest('[data-measurement]')?.dataset.measurement} : null;
    }
    this.pointers.set(event.pointerId, {...point, origin: point});
    if (this.pointers.size > 1) {this.multitouch = true; this.moved = true;}
    this.viewport.setPointerCapture(event.pointerId);
    this.viewport.classList.add('is-panning');
  }
  pointerMove(event) {
    const old = this.pointers.get(event.pointerId);
    if (!old) return;
    const before = [...this.pointers.values()];
    const next = this.point(event);
    this.pointers.set(event.pointerId, {...next, origin: old.origin});
    if (Math.hypot(next.x - old.origin.x, next.y - old.origin.y) > 4) this.moved = true;
    if (this.pointers.size >= 2) {
      const after = [...this.pointers.values()];
      const a = {x: (before[0].x + before[1].x) / 2, y: (before[0].y + before[1].y) / 2};
      const b = {x: (after[0].x + after[1].x) / 2, y: (after[0].y + after[1].y) / 2};
      const oldDistance = Math.hypot(before[0].x - before[1].x, before[0].y - before[1].y);
      const newDistance = Math.hypot(after[0].x - after[1].x, after[0].y - after[1].y);
      if (oldDistance > 2) this.zoomBy(newDistance / oldDistance, a);
      this.pan(b.x - a.x, b.y - a.y);
    } else if (this.moved) this.pan(next.x - old.x, next.y - old.y);
  }
  pointerEnd(event, cancelled = false) {
    if (!this.pointers.has(event.pointerId)) return;
    this.pointers.delete(event.pointerId);
    if (cancelled) this.moved = true;
    if (this.viewport.hasPointerCapture(event.pointerId)) this.viewport.releasePointerCapture(event.pointerId);
    if (!this.pointers.size) {
      this.viewport.classList.remove('is-panning');
      if (!this.moved && !this.multitouch && this.pick) this.onPick({...this.pick});
      this.pick = null;
    }
  }
}
