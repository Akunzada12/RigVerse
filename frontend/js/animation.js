/** Recording, playback and export of animation clips. */
export class Recorder {
  constructor() { this.frames = []; this.active = false; }
  start() { this.frames = []; this.active = true; this.origin = performance.now(); }
  add({ root, bones, action, basic }) {
    if (this.active && this.frames.length < 18000) {
      this.frames.push({ t: (performance.now() - this.origin) / 1000, root, bones, action, basic });
    }
  }
  stop() { this.active = false; return this.frames; }
}

export class Player {
  constructor(onFrame, onState) {
    this.onFrame = onFrame;
    this.onState = onState;
    this.frames = [];
    this.playing = false;
  }
  load(frames) { this.pause(); this.frames = frames; this.seek(0); }
  get duration() { return this.frames.length ? this.frames.at(-1).t - this.frames[0].t : 0; }

  seek(time) {
    if (!this.frames.length) return;
    this.time = Math.max(0, Math.min(time, this.duration));
    const t = this.frames[0].t + this.time;
    let low = 0, high = this.frames.length - 1;
    while (low < high) {
      const mid = (low + high + 1) >> 1;
      if (this.frames[mid].t <= t) low = mid; else high = mid - 1;
    }
    this.onFrame(this.frames[low]);
    this.onState(this);
  }

  play(loop = true, onEnd) {
    if (!this.frames.length) return;
    this.playing = true;
    let start = performance.now() - (this.time < this.duration ? this.time : 0) * 1000;
    const tick = () => {
      if (!this.playing) return;
      let t = (performance.now() - start) / 1000;
      if (t >= this.duration) {
        if (!loop) { this.seek(this.duration); this.pause(); onEnd?.(); return; }
        start = performance.now();
        t = 0;
      }
      this.seek(t);
      this.raf = requestAnimationFrame(tick);
    };
    tick();
    this.onState(this);
  }

  pause() {
    this.playing = false;
    cancelAnimationFrame(this.raf);
    this.onState(this);
  }
}

export function download(data, filename, type = 'application/octet-stream') {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(data instanceof Blob ? data : new Blob([data], { type }));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}

export function recordCanvas(canvas, player) {
  return new Promise((resolve, reject) => {
    if (!window.MediaRecorder) return reject(new Error('This browser cannot record video.'));
    const chunks = [];
    const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: 'video/webm' });
    recorder.ondataavailable = e => chunks.push(e.data);
    recorder.onstop = () => resolve(new Blob(chunks, { type: 'video/webm' }));
    player.seek(0);
    recorder.start();
    player.play(false, () => recorder.stop());
  });
}
