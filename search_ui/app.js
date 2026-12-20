const form = document.querySelector('#search-form');
const input = document.querySelector('#query');
const button = document.querySelector('#search-button');
const grid = document.querySelector('#results');
const empty = document.querySelector('#empty-state');
const message = document.querySelector('#message');
const searchMode = document.querySelector('#search-mode');
let busy = false;

function updateModeNote() {
  document.querySelector('#mode-note').textContent = searchMode.value === 'keyword'
    ? 'All query words must appear in the title or description.'
    : searchMode.value === 'semantic'
      ? 'Combines semantic similarity with title and description matching; each video version is ranked separately.'
      : 'Baseline: raw Omni cosine similarity; results may be unreliable.';
}
searchMode.addEventListener('change', updateModeNote);
updateModeNote();

function announce(text, error = false) {
  message.textContent = text;
  message.className = `message${text ? ' visible' : ''}${error ? ' error' : ''}`;
}

function updateStatus(data) {
  document.querySelector('#library-count').textContent = `${data.count} videos in your library`;
  let note;
  if (data.described === 0) {
    note = 'Titles only · Video descriptions will join search when available.';
  } else if (data.described === data.count) {
    note = 'Searching English video titles and descriptions.';
  } else {
    note = `Searching titles · ${data.described} of ${data.count} videos also have descriptions.`;
  }
  document.querySelector('#index-note').textContent = note;
}

async function readResponse(response) {
  let data;
  try { data = await response.json(); }
  catch { throw new Error('The search service did not respond. Check that the local app is running.'); }
  if (!response.ok) throw new Error(data.error || 'Something went wrong. Please try again.');
  return data;
}

async function runSearch(query) {
  if (busy) return;
  query = query.trim();
  if (!query) { announce('Enter an English keyword or sentence to search.', true); input.focus(); return; }
  input.value = query;
  busy = true;
  button.disabled = true;
  button.querySelector('span').textContent = 'Searching…';
  grid.setAttribute('aria-busy', 'true');
  announce('Finding your closest matches…');
  try {
    const data = await readResponse(await fetch('/api/search', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({query, mode: searchMode.value}),
    }));
    updateStatus(data);
    document.querySelectorAll('video').forEach(video => { video.pause(); video.removeAttribute('src'); video.load(); });
    grid.replaceChildren();
    empty.hidden = true;
    const results = data.results;
    document.querySelector('#results-heading').textContent = `Matches for “${query}”`;
    document.querySelector('#result-count').textContent = `${results.length} CLOSEST ${results.length === 1 ? 'VIDEO' : 'VIDEOS'}`;
    results.forEach((result, index) => window.renderVideoCard(result, index, grid));
    announce(results.length ? '' : 'No matching videos. Try fewer keywords or different wording.');
  } catch (error) {
    announce(error.message, true);
  } finally {
    busy = false;
    button.disabled = false;
    button.querySelector('span').textContent = 'Find videos';
    grid.setAttribute('aria-busy', 'false');
  }
}

form.addEventListener('submit', event => { event.preventDefault(); runSearch(input.value); });
document.querySelectorAll('[data-query]').forEach(chip => {
  chip.addEventListener('click', () => runSearch(chip.dataset.query));
});
fetch('/api/status').then(readResponse).then(updateStatus).catch(error => {
  document.querySelector('#library-count').textContent = 'Library unavailable';
  document.querySelector('#index-note').textContent = '';
  announce(error.message, true);
});
