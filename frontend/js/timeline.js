/** Action timeline: one row per action, filled while that action is recognised. */
export const ACTIONS = ['idle', 'walking', 'jumping', 'waving', 'clapping', 'squatting'];
const WINDOW = 20; // seconds of history in the live view
const RULER = 18;

export class Timeline {
  constructor(canvas) {
    this.canvas = canvas;
    this.history = [];
    this.clip = null; // frames being reviewed, or null for the live view
    this.recordedFrom = null;
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  clear() { this.history = []; this.draw(); }
  show(clip) { this.clip = clip; this.draw(); }

  push(t, action) {
    this.history.push({ t, action });
    while (this.history[0].t < t - WINDOW - 1) this.history.shift();
    if (!this.clip) this.draw();
  }

  draw() {
    const { canvas } = this, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w) return;
    const ratio = Math.min(devicePixelRatio, 2);
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    const ctx = canvas.getContext('2d'), css = getComputedStyle(document.documentElement);
    const color = name => css.getPropertyValue(name).trim();
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const frames = this.clip || this.history, row = (h - RULER) / ACTIONS.length;
    const end = frames.length ? frames.at(-1).t : 0;
    const start = this.clip ? frames[0].t : end - WINDOW;
    const span = Math.max(end - start, 0.1), x = t => (t - start) / span * w;

    ctx.fillStyle = color('--panel');
    for (let i = 0; i < ACTIONS.length; i++) ctx.fillRect(0, i * row + 1, w, row - 2);

    // Time ruler: seconds into the take, or seconds before now.
    ctx.font = '11px Archivo, sans-serif';
    ctx.textBaseline = 'bottom';
    const step = [0.5, 1, 2, 5, 10, 30, 60, 120].find(s => s / span * w >= 70) || 300;
    for (let s = 0; s <= span + 1e-6; s += step) {
      const at = this.clip ? s / span * w : w - s / span * w;
      ctx.fillStyle = color('--line');
      ctx.fillRect(Math.min(Math.round(at), w - 1), 0, 1, h - RULER);
      ctx.fillStyle = color('--muted');
      ctx.textAlign = at < 12 ? 'left' : at > w - 20 ? 'right' : 'center';
      ctx.fillText(this.clip ? `${s} s` : s ? `-${s} s` : 'now', at, h);
    }

    ctx.fillStyle = color('--set');
    for (let i = 0; i < frames.length;) {
      let j = i + 1;
      while (j < frames.length && frames[j].action === frames[i].action && frames[j].t - frames[j - 1].t < 0.5) j++;
      const index = ACTIONS.indexOf(frames[i].action);
      const until = j < frames.length && frames[j].t - frames[j - 1].t < 0.5 ? frames[j].t : frames[j - 1].t;
      if (index >= 0) {
        const from = Math.max(0, x(frames[i].t));
        ctx.beginPath();
        ctx.roundRect(from, index * row + 3, Math.max(2, x(until) - from - 1), row - 6, 3);
        ctx.fill();
      }
      i = j;
    }

    if (!this.clip && this.recordedFrom !== null) {
      const from = Math.max(0, x(this.recordedFrom));
      ctx.fillStyle = color('--rec');
      ctx.fillRect(from, h - RULER, w - from, 2);
    }
  }
}
