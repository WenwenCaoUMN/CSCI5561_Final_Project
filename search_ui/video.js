const form = document.querySelector('#video-search-form');
const select = document.querySelector('#query-video');
const scope = document.querySelector('#search-scope');
const input = document.querySelector('#video-upload');
const findButton = document.querySelector('#find-similar');
const buildButton = document.querySelector('#build-index');
const message = document.querySelector('#message');
const grid = document.querySelector('#results');
const poster = document.querySelector('#query-poster');
const player = document.querySelector('#query-player');
const play = document.querySelector('#play-query');
let videos = [], status = {}, mode = 'library', busy = false, uploaded = null;

function announce(text, error = false) {
  message.textContent = text;
  message.className = `message${text ? ' visible' : ''}${error ? ' error' : ''}`;
}

async function read(response) {
  let data;
  try { data = await response.json(); }
  catch { throw new Error(`The server returned an unexpected response (HTTP ${response.status}). Check the server log or restart the video search service.`); }
  if (!response.ok) throw new Error(data.error || 'The operation failed. Please try again.');
  return data;
}

function updateStatus(data) {
  status = data;
  document.querySelector('#library-count').textContent = `${data.total} videos · ${data.indexed} indexed`;
  const count = scope.value === 'originals' ? data.indexed_originals : data.indexed;
  const total = scope.value === 'originals' ? data.originals : data.total;
  document.querySelector('#index-count').textContent = `${count} of ${total} search candidates indexed`;
  let detail = `${Number(data.dimension).toLocaleString()} dimensions · visual + audio + text · cosine similarity`;
  if (!count) detail = data.runtime_configured || data.can_build
    ? 'Build the composite index to enable video matching.'
    : 'Composite embeddings have not been generated. Configure the Qwen2.5-Omni runtime or provide existing features to begin.';
  if (data.invalid) detail += ` · ${data.invalid} invalid vectors skipped`;
  document.querySelector('#index-detail').textContent = detail;
  updateControls();
}

function updateControls() {
  const record = videos.find(video => video.id === select.value);
  let candidates = scope.value === 'originals' ? status.indexed_originals : status.indexed;
  if (mode === 'library' && record?.indexed && (scope.value === 'all' || record.group === 'Original')) candidates--;
  const queryReady = mode === 'upload' ? !!uploaded : record && (record.indexed || record.can_prepare || status.runtime_configured);
  findButton.disabled = busy || !candidates || !queryReady;
  buildButton.disabled = busy || !status.can_build;
  select.disabled = busy;
  scope.disabled = busy;
  input.disabled = busy;
  document.querySelectorAll('[data-mode]').forEach(button => { button.disabled = busy; });
  document.querySelector('#query-note').textContent = record?.indexed
    ? `${record.group} · Composite embedding ready`
    : 'This video needs a video + audio + text embedding before it can be used as a query.';
}

function showQuery() {
  player.pause();
  player.removeAttribute('src');
  player.load();
  player.hidden = true;
  play.hidden = true;
  poster.hidden = true;
  player.dataset.compatible = '';
  const record = videos.find(video => video.id === select.value);
  if (mode === 'library' && record) {
    poster.src = `/api/poster/${record.id}`;
    poster.hidden = false;
    play.hidden = false;
    play.disabled = false;
    document.querySelector('#query-heading').textContent = record.title;
    document.querySelector('#query-group').textContent = record.group;
    document.querySelector('#query-filename').textContent = record.filename;
  } else {
    document.querySelector('#query-heading').textContent = uploaded ? uploaded.name : 'Upload a query video';
    document.querySelector('#query-group').textContent = 'UPLOADED QUERY';
    document.querySelector('#query-filename').textContent = uploaded
      ? `${(uploaded.size / (1024 * 1024)).toFixed(1)} MB · ${status.runtime_configured ? 'Video, audio, and description will be encoded together.' : 'Indexed files can be reused. New external videos require GPU extraction in Colab or a configured local GPU runtime.'}`
      : 'MP4 and MOV supported.';
  }
  updateControls();
}

play.addEventListener('click', () => {
  const record = videos.find(video => video.id === select.value);
  if (!record) return;
  player.hidden = false;
  player.src = `/api/video/${record.id}`;
  player.play().catch(() => {});
});
player.addEventListener('playing', () => { poster.hidden = true; play.hidden = true; });
player.addEventListener('error', () => {
  if (!player.getAttribute('src')) return;
  if (!player.dataset.compatible) {
    player.dataset.compatible = 'true';
    player.src += '?compatible=1';
    player.play().catch(() => {});
  }
});

async function loadLibrary() {
  const data = await read(await fetch('/api/library'));
  const previous = select.value;
  videos = data.videos;
  select.replaceChildren();
  const groups = new Map();
  for (const record of videos) {
    if (!groups.has(record.group)) {
      const group = document.createElement('optgroup');
      group.label = record.group;
      groups.set(record.group, group);
      select.appendChild(group);
    }
    const option = document.createElement('option');
    option.value = record.id;
    option.textContent = `${record.title}${record.indexed ? ' · indexed' : ''}`;
    groups.get(record.group).appendChild(option);
  }
  if (videos.some(video => video.id === previous)) select.value = previous;
  updateStatus(data);
  showQuery();
}

async function followJob(identifier) {
  while (true) {
    const job = await read(await fetch(`/api/jobs/${identifier}`));
    announce(job.message);
    if (job.state === 'failed') throw new Error(job.message);
    if (job.state === 'done') return job;
    await new Promise(resolve => setTimeout(resolve, 700));
  }
}

async function runOperation(action) {
  if (busy) return;
  busy = true;
  updateControls();
  grid.setAttribute('aria-busy', 'true');
  announce('Preparing…');
  try { await action(); }
  catch (error) { announce(error.message, true); }
  finally {
    busy = false;
    grid.setAttribute('aria-busy', 'false');
    updateControls();
  }
}

form.addEventListener('submit', event => {
  event.preventDefault();
  if (findButton.disabled) return;
  runOperation(async () => {
    let options;
    if (mode === 'upload') {
      const body = new FormData();
      body.append('video', uploaded);
      body.append('title', document.querySelector('#query-title').value);
      body.append('scope', scope.value);
      options = {method: 'POST', body};
    } else {
      options = {method: 'POST', headers: {'Content-Type':'application/json'}, body:JSON.stringify({query_id:select.value, scope:scope.value})};
    }
    const started = await read(await fetch('/api/search', options));
    const job = await followJob(started.job_id);
    document.querySelectorAll('#results video').forEach(video => { video.pause(); video.removeAttribute('src'); video.load(); });
    grid.replaceChildren();
    job.results.forEach((result, index) => window.renderVideoCard(result, index, grid));
    document.querySelector('#empty-state').hidden = true;
    document.querySelector('#results-heading').textContent = `Similar to “${job.query.title}”`;
    document.querySelector('#result-count').textContent = `${job.results.length} CLOSEST VIDEOS`;
    updateStatus(job.status);
    announce(`${job.results.length} results ranked using the full video + audio + text embedding.`);
  });
});

buildButton.addEventListener('click', () => runOperation(async () => {
  const response = await read(await fetch('/api/build-index', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({scope:scope.value})}));
  const job = await followJob(response.job_id);
  await loadLibrary();
  announce(job.message);
}));
select.addEventListener('change', showQuery);
scope.addEventListener('change', () => updateStatus(status));
document.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => {
  mode = button.dataset.mode;
  document.querySelectorAll('[data-mode]').forEach(tab => {
    tab.classList.toggle('active', tab === button);
    tab.setAttribute('aria-pressed', String(tab === button));
  });
  document.querySelector('#library-source').hidden = mode !== 'library';
  document.querySelector('#upload-source').hidden = mode !== 'upload';
  showQuery();
}));

function useFile(file) {
  if (!file) return;
  if (!/\.(mp4|mov)$/i.test(file.name)) { announce('Choose an MP4 or MOV video.', true); return; }
  if (file.size > 512 * 1024 * 1024) { announce('The query video must be smaller than 512 MB.', true); return; }
  uploaded = file;
  document.querySelector('#upload-label').textContent = file.name;
  showQuery();
}
input.addEventListener('change', () => useFile(input.files[0]));
const uploadArea = document.querySelector('.upload-area');
uploadArea.addEventListener('dragover', event => { event.preventDefault(); uploadArea.classList.add('drag-over'); });
uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('drag-over'));
uploadArea.addEventListener('drop', event => { event.preventDefault(); uploadArea.classList.remove('drag-over'); if (!busy) useFile(event.dataTransfer.files[0]); });
loadLibrary().catch(error => announce(error.message, true));
