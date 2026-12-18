const MESSAGES = {
  NotAllowedError: 'Camera permission was blocked. Allow it from the icon in the address bar, then try again.',
  NotFoundError: 'No camera was found. Connect a webcam, or upload a video instead.',
  NotReadableError: 'The camera is busy. Close other apps that use it (Zoom, Teams, Camera) and try again.',
};
const LINKS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32]];

export class Webcam {
  constructor(video, overlay) {
    this.video = video;
    this.overlay = overlay;
    this.canvas = document.createElement('canvas');
    this.stream = null;
  }

  async start() {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('This browser cannot use the camera here. Open http://localhost:8000 in Chrome or Edge.');
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    } catch (error) {
      throw new Error(MESSAGES[error.name] || `Could not start the camera: ${error.message}`);
    }
    this.video.srcObject = this.stream;
    await this.video.play();
    this.canvas.width = 640;
    this.canvas.height = Math.round(640 * this.video.videoHeight / this.video.videoWidth) || 480;
    this.overlay.width = this.canvas.width;
    this.overlay.height = this.canvas.height;
    this.overlay.parentElement.style.aspectRatio = `${this.canvas.width}/${this.canvas.height}`;
  }

  stop() {
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = this.video.srcObject = null;
    this.draw([]);
  }

  grab() {
    this.canvas.getContext('2d').drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
    return new Promise(resolve => this.canvas.toBlob(resolve, 'image/jpeg', 0.75));
  }

  draw(points) {
    const { width: w, height: h } = this.overlay;
    const ctx = this.overlay.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    if (!points.length) return;
    ctx.lineWidth = 3;
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--set');
    for (const [a, b] of LINKS) {
      if (points[a][2] < 0.5 || points[b][2] < 0.5) continue;
      ctx.beginPath();
      ctx.moveTo(points[a][0] * w, points[a][1] * h);
      ctx.lineTo(points[b][0] * w, points[b][1] * h);
      ctx.stroke();
    }
    ctx.fillStyle = '#ffffff';
    for (const [x, y, v] of points) {
      if (v < 0.5) continue;
      ctx.beginPath();
      ctx.arc(x * w, y * h, 4, 0, 7);
      ctx.fill();
    }
  }
}
