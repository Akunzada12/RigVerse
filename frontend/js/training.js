const $ = id => document.getElementById(id);
const percent = value => `${(value * 100).toFixed(1)}%`;
let shownReport, wasRunning = false;

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : `Request failed (${response.status})`);
  return body;
}

function problem(text) { $('problem').textContent = text; $('problem').hidden = !text; }

/** Fill a table. The first row is the header; `headers` leading cells of each row are row headers. */
function fill(table, rows, headers = 1, style = () => {}) {
  const head = document.createElement('thead'), body = document.createElement('tbody');
  rows.forEach((cells, r) => {
    const tr = (r ? body : head).insertRow();
    cells.forEach((value, c) => {
      const heading = !r || c < headers;
      const cell = heading ? document.createElement('th') : document.createElement('td');
      if (heading) cell.scope = r ? 'row' : 'col';
      cell.textContent = value;
      style(cell, r, c, tr);
      tr.append(cell);
    });
  });
  table.replaceChildren(head, body);
}

function showStage(name, stage) {
  const running = stage?.state === 'running';
  const bar = $(`${name}Bar`);
  bar.hidden = !running;
  if (stage?.total) { bar.max = stage.total; bar.value = stage.done; } else bar.removeAttribute('value');
  $(`${name}State`).textContent = !stage ? 'Not run yet'
    : running ? `${stage.message}${stage.total > 1 ? ` (${stage.done + 1} of ${stage.total})` : ''}`
      : `${stage.state === 'failed' ? 'Failed: ' : ''}${stage.message} (${new Date(stage.updated).toLocaleString()})`;
}

function showOverview(data) {
  const unit = data.split_by === 'participant' ? 'people' : 'sessions';
  $('coverageTitle').textContent = data.split_by === 'participant' ? 'People recorded per action' : 'Sessions recorded per action';
  $('coverage').replaceChildren(...data.actions.map(action => {
    const li = document.createElement('li'), name = document.createElement('b');
    const count = document.createElement('span'), bar = document.createElement('i'), n = data.coverage[action];
    name.textContent = action;
    count.textContent = n < data.needed ? `${n} of ${data.needed}` : n;
    bar.style.setProperty('--part', `${Math.min(1, n / data.needed) * 100}%`);
    name.append(count);
    li.append(name, bar);
    return li;
  }));
  $('sessions').hidden = !data.clips;
  $('noClips').hidden = data.clips > 0;
  fill($('sessions'), [['Person', 'Session', ...data.actions, 'Clips'],
    ...data.sessions.map(s => [s.participant, s.session, ...s.counts, s.counts.reduce((a, b) => a + b, 0)])], 2);

  const ready = !data.problems.length, { job } = data;
  $('ready').textContent = !ready
    ? `Every action needs ${data.needed} separate sessions before a fair test is possible. Still missing: ${data.problems.join('; ')}.`
    : `Ready. Whole ${unit} are kept out of training and used only for testing.${
      unit === 'sessions' ? ' Record at least 3 people to measure how well it works on someone new.' : ''}`;
  $('record').disabled = job.running;
  $('features').disabled = job.running || !data.clips;
  $('train').disabled = job.running || !ready;
  $('recordState').textContent = job.name !== 'record' ? '' : job.running ? 'The recorder window is open.'
    : job.log.at(-1) || '';
  showStage('features', data.stages.features);
  showStage('train', data.stages.train);
  $('logBox').hidden = !job.log.length;
  $('log').textContent = job.log.join('\n');
  return job.running || Object.values(data.stages).some(s => s.state === 'running');
}

function showReport(report) {
  const real = report?.data_source === 'real';
  $('results').hidden = !real;
  if (!real) {
    $('resultsNote').textContent = report
      ? 'No results from real recordings yet. RigVerse is still using the demo classifier made from generated motion, and its scores mean nothing.'
      : 'No results yet.';
    return;
  }
  const unseen = report.subject_independent ? 'people the models never saw' : 'sessions the models never saw';
  $('resultsNote').textContent = `Tested on ${unseen}: ${report.groups_test.join(', ')}. `
    + `${report.clips_test} test clips (${report.windows_test} windows), ${report.clips_train} training clips. ${report.best} `
    + 'had the best cross-validation F1 and is used by RigVerse.'
    + (report.subject_independent ? '' : ' The same person can be in training and test, so expect lower scores on someone new.');
  const names = Object.keys(report.models);
  fill($('scores'), [['Model', 'Accuracy', 'Precision', 'Recall', 'F1 score', 'Cross-validation F1'],
    ...names.map(name => {
      const { test, cv } = report.models[name];
      return [name, ...[test.accuracy, test.precision, test.recall, test.f1, cv.f1].map(percent)];
    })], 1, (cell, r, c, tr) => { if (r && names[r - 1] === report.best) tr.className = 'best'; });
  $('matrixTitle').textContent = `Where ${report.best} gets confused`;
  const totals = report.confusion_matrix.map(row => row.reduce((a, b) => a + b, 0));
  fill($('matrix'), [['Action', ...report.labels, 'Recall'],
    ...report.confusion_matrix.map((row, i) => [report.labels[i], ...row, percent(report.per_action[report.labels[i]].recall)])],
  1, (cell, r, c) => {
    if (!r || !c) return;
    const share = c <= report.labels.length ? report.confusion_matrix[r - 1][c - 1] / (totals[r - 1] || 1) : 0;
    cell.style.setProperty('--share', `${share * 100}%`);
    cell.classList.toggle('strong', share > 0.45);
    if (c <= report.labels.length) {
      cell.title = `${report.labels[r - 1]} recognised as ${report.labels[c - 1]}: ${cell.textContent} of ${totals[r - 1]} windows`;
    }
  });
}

async function refresh() {
  const running = showOverview(await api('/api/training/overview'));
  if (shownReport === undefined || running || wasRunning) {
    const report = await api('/api/model-report');
    if (report?.created !== shownReport?.created || shownReport === undefined) showReport(report);
    shownReport = report;
  }
  wasRunning = running;
}

let offline = false;
async function poll() {
  try {
    await refresh();
    if (offline) problem('');
    offline = false;
  } catch (error) {
    offline = true;
    problem(`Cannot read the training status: ${error.message}`);
  }
  setTimeout(poll, 1500);
}

async function start(job) {
  problem('');
  try {
    await api('/api/training/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job, participant: $('participant').value }),
    });
    await refresh();
  } catch (error) { problem(error.message); }
}
for (const job of ['record', 'features', 'train']) $(job).onclick = () => start(job);
poll();
