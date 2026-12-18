import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';

const SPREAD = 0.85; // metres either side of centre while comparing
// Live poses arrive ~25-40 times a second; the view is drawn ~60 times a second. Between updates each bone
// glides towards its newest rotation with this time constant. It is short on purpose: the server has already
// smoothed the motion, so this only removes the steps between updates (63% of the way in 35 ms, 95% in 105 ms).
const GLIDE_S = 0.035;

export class Stage {
  constructor(container, labels) {
    this.container = container;
    this.labels = labels; // captions for figures[0] and figures[1]
    this.figures = [];
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    container.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(36, 1, 0.1, 50);
    this.camera.position.set(0, 1.35, 4.4);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.95, 0);
    this.controls.enablePan = false;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 9;

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x9a8f86, 2.1));
    const sun = new THREE.DirectionalLight(0xfff6ea, 2.2);
    sun.position.set(2, 4, 3);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.radius = 5;
    this.scene.add(sun);
    // Only the shadow is drawn, so the page's backdrop reads as one seamless studio sweep.
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(14, 14), new THREE.ShadowMaterial({ opacity: 0.28 }));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this.scene.add(floor);

    new ResizeObserver(() => this.resize()).observe(container);
    this.fps = 0;
    let last = performance.now();
    this.renderer.setAnimationLoop(now => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (dt > 0) this.fps = this.fps ? this.fps * 0.95 + 0.05 / dt : 1 / dt;
      this.glide(dt);
      this.controls.update();
      this.placeLabels();
      this.renderer.render(this.scene, this.camera);
    });
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.container;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  async load(id) {
    const ticket = (this.ticket = (this.ticket || 0) + 1);
    const url = `assets/characters/${id}.glb`;
    const loaded = await Promise.all((this.comparing ? [url, url] : [url]).map(u => new GLTFLoader().loadAsync(u)));
    if (ticket !== this.ticket) return; // a newer choice won
    for (const figure of this.figures) this.scene.remove(figure.stand, figure.helper);
    // figures[0] is the animated character, figures[1] its plain copy while comparing.
    this.figures = loaded.map((gltf, i) => this.prepare(gltf.scene, loaded.length < 2 ? 0 : i ? -SPREAD : SPREAD));
  }

  get model() { return this.figures[0]?.model; }

  prepare(model, x) {
    model.updateMatrixWorld(true);
    const bones = [], stand = new THREE.Group(), top = new THREE.Box3().setFromObject(model).max.y;
    model.traverse(node => {
      if (node.isMesh) { node.castShadow = true; node.frustumCulled = false; }
      if (!node.isBone) return;
      bones.push({
        node,
        restWorld: node.getWorldQuaternion(new THREE.Quaternion()),
        restLocal: node.quaternion.clone(),
        restPosition: node.position.clone(),
        parentRest: node.parent.getWorldQuaternion(new THREE.Quaternion()),
      });
    });
    const helper = new THREE.SkeletonHelper(model);
    helper.visible = !!this.showBones;
    const tint = helper.geometry.getAttribute('color');
    for (let i = 0; i < tint.count; i++) tint.setXYZ(i, 0.01, 0.01, 0.012); // dark, to show on any backdrop
    stand.position.x = x;
    stand.add(model);
    this.scene.add(stand, helper);
    return { model, bones, stand, helper, top };
  }

  /** Show the character twice: plain motion transfer beside the exaggerated version. */
  async setComparing(on, id) {
    this.comparing = on;
    const offset = this.camera.position.clone().sub(this.controls.target);
    this.camera.position.copy(this.controls.target).add(offset.setLength(this.distance));
    await this.load(id);
  }

  placeLabels() {
    const on = this.figures.length > 1;
    this.labels.forEach((label, i) => {
      label.hidden = !on;
      if (!on) return;
      const spot = new THREE.Vector3(this.figures[i].stand.position.x, this.figures[i].top + 0.1, 0).project(this.camera);
      label.style.left = `${(spot.x + 1) / 2 * this.container.clientWidth}px`;
      label.style.top = `${(1 - spot.y) / 2 * this.container.clientHeight}px`;
    });
  }

  /** Solid background for video export (the page's backdrop is not part of the canvas). */
  setBackdrop(color) { this.scene.background = color ? new THREE.Color(color) : null; }

  /** Camera distance that fits one character, or both side by side even in a narrow window. */
  get distance() {
    return this.comparing ? Math.min(9, Math.max(4.42, 1.75 / (Math.tan(Math.PI / 10) * this.camera.aspect))) : 4.42;
  }

  view(name) {
    const turn = { front: 0, angle: Math.PI / 4.5, side: Math.PI / 2 }[name];
    this.camera.position.set(this.distance * Math.sin(turn), 1.35, this.distance * Math.cos(turn));
    this.controls.update();
  }

  setSkeletonVisible(on) {
    this.showBones = on;
    for (const { helper } of this.figures) helper.visible = on;
  }

  /** Local transforms for a pose given as world-space rotation offsets from the rest pose. */
  solve(bones, root, figure = this.figures[0]) {
    const world = new Map(), out = [];
    for (const bone of figure.bones) { // parents come before children
      const parent = world.get(bone.node.parent) || bone.parentRest;
      const q = bones[bone.node.name];
      const target = q
        ? new THREE.Quaternion(...q).multiply(bone.restWorld)
        : parent.clone().multiply(bone.restLocal);
      world.set(bone.node, target);
      const local = parent.clone().invert().multiply(target).normalize();
      let position = null;
      if (bone.node.name === 'hips') {
        position = new THREE.Vector3(...root)
          .applyQuaternion(bone.parentRest.clone().invert()).add(bone.restPosition);
      }
      out.push({ node: bone.node, local, position });
    }
    return out;
  }

  /** frame.basic is the same moment without exaggeration (missing in takes saved by older versions).
   *  live: glide there over the next rendered frames (camera and test motion). Otherwise (playback,
   *  scrubbing, export) the pose is set exactly, so recorded takes look the same as before. */
  apply(frame, live = false) {
    this.figures.forEach((figure, i) => {
      const { bones, root: [x, y, z] } = (i && frame.basic) || frame;
      const root = [this.figures.length > 1 ? 0 : x, y, z]; // side by side, both stay on their marks
      const solved = this.solve(bones, root, figure);
      figure.targets = live ? solved : null;
      if (live) return;
      for (const { node, local, position } of solved) {
        node.quaternion.copy(local);
        if (position) node.position.copy(position);
      }
    });
  }

  /** Move every bone part of the way to its live target: quaternion SLERP, frame-rate independent. */
  glide(dt) {
    const amount = 1 - Math.exp(-dt / GLIDE_S);
    for (const figure of this.figures) {
      if (!figure.targets) continue;
      for (const { node, local, position } of figure.targets) {
        node.quaternion.slerp(local, amount);
        if (position) node.position.lerp(position, amount);
      }
    }
  }

  rest() { this.apply({ bones: {}, root: [0, 0, 0] }); }

  async exportGLB(frames) {
    const times = frames.map(f => f.t - frames[0].t);
    const rotations = new Map(), positions = [];
    for (const frame of frames) {
      for (const { node, local, position } of this.solve(frame.bones, frame.root)) {
        if (!rotations.has(node.name)) rotations.set(node.name, []);
        rotations.get(node.name).push(local.x, local.y, local.z, local.w);
        if (position) positions.push(position.x, position.y, position.z);
      }
    }
    const tracks = [...rotations].map(([name, v]) => new THREE.QuaternionKeyframeTrack(`${name}.quaternion`, times, v));
    tracks.push(new THREE.VectorKeyframeTrack('hips.position', times, positions));
    this.rest();
    return new GLTFExporter().parseAsync(this.model, {
      binary: true, animations: [new THREE.AnimationClip('rigverse', -1, tracks)],
    });
  }
}

/** Head-and-shoulders pictures of the characters, as transparent PNG data URLs. */
export async function portraits(ids, onReady) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(192, 240);
  const camera = new THREE.PerspectiveCamera(24, 192 / 240, 0.1, 20);
  const sun = new THREE.DirectionalLight(0xfff6ea, 2.2);
  sun.position.set(2, 3, 4);
  try {
    for (const id of ids) {
      const { scene: model } = await new GLTFLoader().loadAsync(`assets/characters/${id}.glb`);
      const scene = new THREE.Scene();
      scene.add(model, sun, new THREE.HemisphereLight(0xffffff, 0x9a8f86, 2.1));
      model.updateMatrixWorld(true);
      const top = new THREE.Box3().setFromObject(model).max.y;
      const neck = model.getObjectByName('head').getWorldPosition(new THREE.Vector3()).y;
      const height = (top - neck) * 1.9;
      const middle = top + height * 0.1 - height / 2;
      const distance = height / 2 / Math.tan(THREE.MathUtils.degToRad(12));
      camera.position.set(distance * 0.35, middle + 0.05, distance * 0.94);
      camera.lookAt(0, middle, 0);
      renderer.render(scene, camera);
      onReady(id, renderer.domElement.toDataURL());
    }
  } finally {
    renderer.dispose();
    renderer.forceContextLoss();
  }
}
