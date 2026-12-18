import { Stage, portraits } from './three-scene.js';
import { Webcam } from './webcam.js';
import { Recorder, Player, download, recordCanvas } from './animation.js';
import { Timeline, ACTIONS } from './timeline.js';

const $ = id => document.getElementById(id);
const stage = new Stage($('viewport'), [$('labelEnhanced'), $('labelBasic')]);
const webcam = new Webcam($('video'), $('overlay'));
const recorder = new Recorder();
const timeline = new Timeline($('strip'));
// Backdrop paper for each character, picked to contrast with its clothes. New characters use their own colour.
const SETS = { max: '#efb63c', bolt: '#a3a8f2', pip: '#f5a3ac' };
let cast = {}, testAction = '', recordedAt = 0;
let clip = [], clipCharacter = 'max', character = 'max';
let source = null; // 'camera' | 'test' | null
let socket, waiting = false, sentAt = 0, lastReply = 0, fps = 0, session = 0;

const player = new Player(
  frame => { stage.apply(frame); if (!source) showAction('Playing take', frame.action); },
  p => {
    $('play').textContent = p.playing ? 'Pause' : 'Play';
    $('scrub').value = p.duration ? p.time / p.duration : 0;
    if (!recorder.active) $('clock').textContent = p.duration ? `${(p.time || 0).toFixed(1)} / ${p.duration.toFixed(1)} s` : '0.0 s';
    $('scrub').setAttribute('aria-valuetext', `${(p.time || 0).toFixed(1)} seconds`);
  });

function banner(text) { $('bannerText').textContent = text || ''; $('banner').hidden = !text; }

/** The recognised action, shown on the backdrop, in the corner and on the timeline labels. */
function showAction(label, action, confidence) {
  const known = ACTIONS.includes(action);
  $('action').classList.add('live');
  $('actionLabel').textContent = label;
  $('actionName').textContent = known ? action : action === 'no person' ? 'No person in view' : 'Not sure yet';
  $('confidenceRow').hidden = !known || confidence === undefined;
  $('confidence').value = confidence || 0;
  $('confidenceText').textContent = `${Math.round((confidence || 0) * 100)}% confidence`;
  [...$('rows').children].forEach((row, i) => row.classList.toggle('on', ACTIONS[i] === action));
  setWord(known ? action : '');
}
function showReady(label = 'Ready', text = 'Start the camera or pick a test motion') {
  $('action').classList.remove('live');
  $('actionLabel').textContent = label;
  $('actionName').textContent = text;
  $('confidenceRow').hidden = true;
  [...$('rows').children].forEach(row => row.classList.remove('on'));
  setWord(cast[character]?.name || '');
}
function setWord(text) {
  if ($('word').textContent !== text) { $('word').textContent = text; fitWord(); }
}
function fitWord() {
  const { clientWidth: w, clientHeight: h } = $('viewport'), range = document.createRange();
  if (!$('word').textContent) return;
  $('word').style.fontSize = '100px';
  range.selectNodeContents($('word'));
  $('word').style.fontSize = `${Math.min(w * 0.92 / range.getBoundingClientRect().width * 100, h * 0.46)}px`;
}
new ResizeObserver(fitWord).observe($('viewport'));
document.fonts.ready.then(fitWord);

/** Timeline view: the last seconds live, or the recorded take. */
function showTimeline(view) {
  const review = view === 'take' && clip.length > 1;
  timeline.show(review ? clip : null);
  $('scrub').disabled = !review;
  $('mode').textContent = review ? 'Your take. Drag across the timeline to scrub.' : 'Live, last 20 seconds';
}
const settings = () => ({
  type: 'settings', character, mirror: $('mirror').checked,
  exaggeration: +$('exaggeration').value, smoothing: +$('smoothing').value,
});
const send = message => socket?.readyState === 1 && socket.send(JSON.stringify(message));

function connect() {
  socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/live`);
  socket.onopen = () => { send(settings()); waiting = false; setChip('link', 'Connected'); };
  socket.onclose = () => { waiting = false; setChip('link', 'Reconnecting to the server', true); setTimeout(connect, 1500); };
  socket.onmessage = event => {
    const msg = JSON.parse(event.data);
    if (msg.type === 'saved') {
      $('captureStatus').textContent = `Saved ${msg.frames} frames (${msg.file}).`;
      refreshStatus();
      return;
    }
    if (msg.type === 'notice') { $('notice').textContent = msg.message; return; }
    waiting = false;
    wake();
    if (msg.type === 'error') {
      banner(msg.message);
      if ($('captureStatus').textContent === 'Saving...') $('captureStatus').textContent = 'Nothing was saved.';
      stopSource();
      showReady();
      return;
    }
    if (!source) return;
    const now = performance.now();
    fps = lastReply ? fps * 0.9 + (1000 / (now - lastReply)) * 0.1 : 0;
    lastReply = now;
    stage.apply(msg, true); // live: the 3D view glides to the new pose between server updates
    recorder.add(msg);
    const action = msg.detected ? msg.action : 'no person';
    showAction('Recognised action', action, msg.confidence);
    timeline.push(now / 1000, action);
    if (recorder.active) $('clock').textContent = `${((now - recordedAt) / 1000).toFixed(1)} s`;
    $('fps').textContent = fps.toFixed(0);
    $('latency').textContent = `${(now - sentAt).toFixed(0)} ms`;
    $('detect').textContent = `${msg.detect_ms} ms`;
    $('pipelineMs').textContent = `${Math.max(0, msg.server_ms - msg.detect_ms).toFixed(1)} ms`;
    $('legs').textContent = msg.legs_visible ? 'yes' : 'no';
    if (msg.cpu !== null) {
      $('cpu').textContent = `${msg.cpu.toFixed(0)}%`;
      $('memory').textContent = `${msg.memory_mb} MB`;
    }
    webcam.draw(msg.landmarks);
    if (source === 'camera') {
      $('hint').textContent = !msg.detected ? 'No person detected. Face the camera in good light.'
        : msg.legs_visible ? 'Full body tracked.'
        : 'Step back to show your legs, otherwise walking, jumping and squatting will not work.';
    }
  };
}

/** Called when a reply arrives, so the camera loop sends the next frame at once instead of polling. */
let wake = () => {};

/** One frame in flight at a time: the newest camera image is sent as soon as the previous pose is back,
 *  so frames never queue up and the pose is never more than one round trip old. */
async function loop(id) {
  while (source && id === session) {
    const stalled = waiting && performance.now() - sentAt > 8000;
    if (socket.readyState === 1 && (!waiting || stalled)) {
      const data = source === 'camera' ? await webcam.grab() : null;
      if (id !== session) return;
      waiting = true;
      sentAt = performance.now();
      if (data) socket.send(data);
      else send({ type: 'test_frame', action: testAction });
    }
    // Test motion is paced at 30/s. The camera waits for the reply (wake), with a timer only as a fallback.
    await new Promise(resolve => {
      const timer = setTimeout(resolve, source === 'test' ? 33 : 100);
      if (source === 'camera') wake = () => { clearTimeout(timer); resolve(); };
    });
    wake = () => {};
  }
}

function stopSource() {
  session++;
  source = null;
  waiting = false;
  webcam.stop();
  $('placeholder').hidden = false;
  $('start').disabled = false;
  $('stop').disabled = true;
  $('hint').textContent = 'Stand back far enough that your whole body is in frame.';
  setTest('');
  stopRecording();
  for (const name of ['fps', 'latency', 'detect', 'pipelineMs', 'legs', 'cpu', 'memory']) $(name).textContent = '–';
}

function setTest(action) {
  testAction = action;
  $('placeholder').textContent = 'Camera is off';
  $('test').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.action === action));
}

async function startSource(kind, test = '') {
  stopSource();
  player.pause();
  banner('');
  const id = session;
  try {
    if (kind === 'camera') {
      $('start').disabled = true;
      await webcam.start();
      if (id !== session) return webcam.stop();
      $('placeholder').hidden = true;
    } else {
      setTest(test);
      $('placeholder').hidden = true;
    }
  } catch (error) {
    $('start').disabled = false;
    return banner(error.message);
  }
  source = kind;
  lastReply = fps = 0;
  timeline.clear();
  showTimeline('live');
  $('stop').disabled = false;
  $('start').disabled = kind === 'camera';
  if (kind === 'camera') showReady('Camera on', 'Loading pose detection. The first start can take a while.');
  send({ type: 'reset' });
  send(settings());
  loop(id);
}

function setClip(frames, who) {
  clip = frames;
  clipCharacter = who;
  player.load(frames);
  for (const name of ['play', 'export', 'save']) $(name).disabled = frames.length < 2;
  showTimeline('take');
}

function stopRecording() {
  if (!recorder.active) return;
  const frames = recorder.stop();
  $('record').classList.remove('on');
  $('recordText').textContent = 'Record';
  timeline.recordedFrom = null;
  if (frames.length > 1) setClip(frames, character);
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : `Request failed (${response.status})`);
  }
  return response;
}
const postClip = path => api(path, {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ name: 'take', character: clipCharacter, frames: clip }),
});

async function selectCharacter(id) {
  stopRecording();
  character = id;
  document.documentElement.style.setProperty('--set', SETS[id] || cast[id].color);
  document.querySelectorAll('#characters button').forEach(b => b.setAttribute('aria-pressed', b.dataset.id === id));
  timeline.draw();
  if (!source) showReady();
  send(settings());
  await stage.load(id);
}

function setChip(id, text, warn = false) {
  let chip = $(`chip-${id}`);
  if (!chip) {
    chip = document.createElement('li');
    chip.id = `chip-${id}`;
    $('chips').append(chip);
  }
  chip.className = warn ? 'warn' : '';
  chip.textContent = text;
}

async function refreshStatus() {
  const status = await (await api('/api/status')).json();
  if (!$('characters').children.length) {
    cast = status.characters;
    for (const [id, c] of Object.entries(cast)) {
      const button = document.createElement('button');
      button.dataset.id = id;
      button.style.setProperty('--own', SETS[id] || c.color);
      button.innerHTML = '<span class="blank"></span><b></b><small></small>';
      button.querySelector('b').textContent = c.name;
      button.querySelector('small').textContent = c.style;
      button.onclick = () => { player.pause(); selectCharacter(id); };
      $('characters').append(button);
    }
    await selectCharacter(character);
    portraits(Object.keys(cast), (id, url) => {
      const image = new Image();
      image.src = url;
      image.alt = '';
      document.querySelector(`#characters [data-id="${id}"] .blank`).replaceWith(image);
    }).catch(() => {}); // the cards still work as plain colour swatches
  }
  setChip('pose', status.pose_model ? 'Pose model ready' : 'Pose model missing', !status.pose_model);
  const model = status.action_model;
  if (!model) setChip('actions', 'No action model', true);
  else if (model.source === 'synthetic') setChip('actions', 'Demo classifier, trained on synthetic data', true);
  else setChip('actions', `${model.name} classifier`);
  if (!status.pose_model) banner('Camera and video need the pose model. Run python scripts/download_model.py. Test motions work without it.');

  const actions = [...$('label').options].map(o => o.value);
  const rows = Object.entries(status.dataset).map(([who, counts]) => [who, ...actions.map(a => counts[a] || 0)]);
  $('counts').replaceChildren(...(rows.length ? [['ID', ...actions.map(a => a.slice(0, 4))], ...rows] : []).map(cells => {
    const tr = document.createElement('tr');
    for (const value of cells) tr.insertCell().textContent = value;
    return tr;
  }));
}

/** Random Forest, SVM and KNN scores from the last training run. */
async function refreshReport() {
  const report = await (await api('/api/model-report')).json();
  $('models').hidden = !report;
  if (!report) return ($('modelsNote').textContent = 'No results yet. Train the models in the training dashboard first.');
  const percent = value => `${(value * 100).toFixed(1)}%`;
  const rows = [['Model', 'Accuracy', 'F1 score'],
    ...Object.entries(report.models).map(([name, m]) => [name, percent(m.test.accuracy), percent(m.test.f1)])];
  $('models').replaceChildren(...rows.map(cells => {
    const tr = document.createElement('tr');
    for (const value of cells) tr.insertCell().textContent = value;
    tr.classList.toggle('best', cells[0] === report.best);
    return tr;
  }));
  $('modelsNote').textContent = `${report.best} is in use (best cross-validation score). ${
    report.data_source === 'synthetic' ? 'These scores come from generated demo motion, so do not quote them in your report.'
      : report.subject_independent ? 'Tested on people the models never saw in training.'
        : 'Fewer than 3 people were recorded, so these scores are not subject independent.'}`;
}

function takeTitle(name) {
  const m = name.match(/(\d{4})-?(\d\d)-?(\d\d)[T_-]?(\d\d)-?(\d\d)-?(\d\d)/);
  return m ? new Date(m[1], m[2] - 1, m[3], m[4], m[5], m[6])
    .toLocaleString([], { dateStyle: 'medium', timeStyle: 'medium' }) : name;
}

async function refreshTakes() {
  const names = await (await api('/api/recordings')).json();
  $('takes').replaceChildren(...names.map(name => {
    const li = document.createElement('li'), button = document.createElement('button');
    button.textContent = takeTitle(name);
    button.title = name;
    button.onclick = async () => {
      const take = await (await api(`/api/recordings/${encodeURIComponent(name)}`)).json();
      stopSource();
      await selectCharacter(take.character);
      setClip(take.frames, take.character);
      player.play();
    };
    li.append(button);
    return li;
  }));
  if (!names.length) $('takes').textContent = 'No takes yet. Record a performance, then press Save take.';
}

$('start').onclick = () => startSource('camera');
$('stop').onclick = () => { stopSource(); player.pause(); showReady(); };
$('bannerClose').onclick = () => banner('');
for (const action of ACTIONS) {
  const row = document.createElement('li'), button = document.createElement('button');
  row.textContent = button.textContent = button.dataset.action = action;
  button.setAttribute('aria-pressed', 'false');
  button.onclick = () => {
    if (testAction === action) { stopSource(); showReady(); }
    else if (source === 'test') setTest(action);
    else startSource('test', action);
  };
  $('rows').append(row);
  $('test').append(button);
}
document.querySelectorAll('[data-view]').forEach(b => (b.onclick = () => stage.view(b.dataset.view)));
for (const name of ['mirror', 'exaggeration', 'smoothing']) {
  $(name).oninput = () => {
    $('exaggerationOut').textContent = (+$('exaggeration').value).toFixed(1);
    $('smoothingOut').textContent = (+$('smoothing').value).toFixed(2);
    if (name !== 'mirror') $(name).style.setProperty('--p', `${$(name).value / $(name).max * 100}%`);
    $('preview').classList.toggle('mirrored', $('mirror').checked);
    send(settings());
  };
}
$('preview').classList.add('mirrored');
$('bones').onchange = () => stage.setSkeletonVisible($('bones').checked);

$('compare').onchange = () => stage.setComparing($('compare').checked, character)
  .then(() => { if (!source && clip.length) player.seek(player.time); })
  .catch(error => banner(error.message));

$('calibrate').onclick = () => {
  if (!source) return ($('notice').textContent = 'Start the camera first, then calibrate.');
  $('notice').textContent = 'Stand straight...';
  setTimeout(() => send({ type: 'calibrate' }), 3000);
};

$('record').onclick = () => {
  if (recorder.active) return stopRecording();
  if (!source) return banner('Start the camera or a test motion before recording.');
  banner('');
  recorder.start();
  recordedAt = performance.now();
  timeline.recordedFrom = recordedAt / 1000;
  showTimeline('live');
  $('record').classList.add('on');
  $('recordText').textContent = 'Stop';
};
$('play').onclick = async () => {
  if (player.playing) return player.pause();
  stopSource();
  if (character !== clipCharacter) await selectCharacter(clipCharacter);
  showTimeline('take');
  player.play();
};
$('scrub').oninput = () => {
  const position = +$('scrub').value; // read first: pausing moves the slider back to the current time
  stopSource();
  player.pause();
  player.seek(position * player.duration);
};

$('upload').onchange = async () => {
  const file = $('upload').files[0];
  if (!file) return;
  stopSource();
  player.pause();
  banner(`Processing ${file.name}. This can take a while.`);
  const form = new FormData();
  form.append('file', file);
  const { type, ...values } = settings();
  values.mirror = false; // a recorded video is shown as filmed
  for (const [key, value] of Object.entries(values)) form.append(key, value);
  try {
    const result = await (await api('/api/video', { method: 'POST', body: form })).json();
    banner('');
    setClip(result.frames, result.character);
    player.play();
  } catch (error) {
    banner(error.message);
  }
  $('upload').value = '';
};

$('save').onclick = async () => {
  try {
    await postClip('/api/recordings');
    banner('');
    $('save').disabled = true;
    refreshTakes().catch(error => banner(error.message));
    $('mode').textContent = `Saved. Find it under Takes.`;
  } catch (error) { banner(error.message); }
};

$('export').onclick = async () => {
  const format = $('format').value;
  stopSource();
  player.pause();
  $('export').disabled = true;
  try {
    if (character !== clipCharacter) await selectCharacter(clipCharacter);
    if (format === 'json') download(JSON.stringify({ character: clipCharacter, frames: clip }), 'rigverse.json', 'application/json');
    if (format === 'bvh') download(await (await postClip('/api/export/bvh')).blob(), 'rigverse.bvh');
    if (format === 'glb') download(await stage.exportGLB(clip), `rigverse-${clipCharacter}.glb`);
    if (format === 'webm') {
      stage.setBackdrop(SETS[clipCharacter] || cast[clipCharacter].color);
      download(await recordCanvas(stage.renderer.domElement, player), 'rigverse.webm');
    }
  } catch (error) { banner(error.message); }
  stage.setBackdrop(null);
  $('export').disabled = false;
};

$('capture').onclick = async () => {
  if (source !== 'camera') return ($('captureStatus').textContent = 'Start the camera first.');
  const seconds = Math.min(30, Math.max(3, +$('seconds').value || 8));
  const id = session, status = text => ($('captureStatus').textContent = text);
  const wait = ms => new Promise(r => setTimeout(r, ms));
  $('capture').disabled = true;
  for (let i = 3; i > 0 && id === session; i--) { status(`Get ready: ${i}`); await wait(1000); }
  if (id === session) {
    send({ type: 'capture_start', label: $('label').value, participant: $('participant').value });
    for (let i = seconds; i > 0 && id === session; i--) { status(`Recording ${$('label').value}: ${i}`); await wait(1000); }
    send({ type: 'capture_stop' });
    status('Saving...');
  } else status('Cancelled.');
  $('capture').disabled = false;
};

document.querySelectorAll('.tab').forEach(tab => {
  tab.onclick = () => {
    document.querySelectorAll('.tab').forEach(t => t.setAttribute('aria-pressed', t === tab));
    document.querySelectorAll('[data-panel]').forEach(p => (p.hidden = p.dataset.panel !== tab.dataset.tab));
    if (tab.dataset.tab === 'data') refreshReport().catch(error => banner(error.message));
    if (tab.dataset.tab === 'takes') refreshTakes().catch(error => banner(error.message));
  };
});

addEventListener('keydown', event => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat || event.target.closest('button, input, select')) return;
  if (event.key === 'r' || event.key === 'R') $('record').click();
  if (event.key === ' ') { event.preventDefault(); $('play').click(); }
});

setInterval(() => { $('renderFps').textContent = stage.fps ? stage.fps.toFixed(0) : '–'; }, 500);
connect();
refreshStatus().catch(error => banner(error.message));
