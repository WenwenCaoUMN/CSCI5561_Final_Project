window.renderVideoCard = function(result, index, container) {
  const fragment = document.querySelector('#video-card-template').content.cloneNode(true);
  const card = fragment.querySelector('.video-card');
  card.style.animationDelay = `${index * 40}ms`;
  card.querySelector('.rank').textContent = `#${String(index + 1).padStart(2, '0')}`;
  card.querySelector('.format-tag').textContent = result.format;
  card.querySelector('.category').textContent = result.category;
  card.querySelector('.similarity').textContent = `${result.score_label || 'Similarity'} ${result.score.toFixed(3)}`;
  card.querySelector('.video-title').textContent = result.title;
  const description = card.querySelector('.description');
  description.textContent = result.description || 'A video description has not been added yet.';
  description.title = result.description;
  description.classList.toggle('missing', !result.description);
  card.querySelector('.source-tag').textContent = result.source_label || (result.has_description ? 'Title + description' : 'Title match');
  const download = card.querySelector('.download');
  download.href = `/api/download/${encodeURIComponent(result.id)}`;
  download.setAttribute('download', result.filename);
  const video = card.querySelector('video');
  const poster = card.querySelector('.video-poster');
  const playButton = card.querySelector('.play-preview');
  const shade = card.querySelector('.poster-shade');
  const playbackNote = card.querySelector('.playback-note');
  const source = `/api/video/${encodeURIComponent(result.id)}`;
  video.setAttribute('aria-label', result.title);
  playButton.setAttribute('aria-label', `Play ${result.title}`);
  poster.src = `/api/poster/${encodeURIComponent(result.id)}`;
  poster.alt = `Preview of ${result.title}`;
  video.poster = `/api/poster/${encodeURIComponent(result.id)}`;
  playButton.addEventListener('click', () => {
    playButton.disabled = true;
    playButton.classList.add('loading');
    playbackNote.textContent = 'Preparing playback…';
    video.hidden = false;
    video.src = source;
    video.play().catch(() => {}); // The error event prepares a compatible source.
  });
  video.addEventListener('play', () => {
    document.querySelectorAll('video').forEach(other => { if (other !== video) other.pause(); });
  });
  video.addEventListener('waiting', () => { playbackNote.textContent = 'Preparing playback…'; });
  video.addEventListener('playing', () => {
    playbackNote.textContent = '';
    poster.hidden = true;
    shade.hidden = true;
    playButton.hidden = true;
  });
  video.addEventListener('loadeddata', () => { playbackNote.textContent = ''; });
  video.addEventListener('error', () => {
    if (!video.dataset.compatible) {
      video.dataset.compatible = 'true';
      playbackNote.textContent = 'Preparing a compatible preview…';
      video.src = `${source}?compatible=1`;
      video.load();
      video.play().catch(() => {});
    } else {
      playbackNote.textContent = 'Preview unavailable. Download the original file to watch it.';
      playButton.disabled = false;
      playButton.classList.remove('loading');
    }
  });
  container.appendChild(fragment);
}

