const $ = (selector) => document.querySelector(selector);
const state = { videos: [], canBrowse: false, playing: null, jobs: [], activeId: null, activeJob: null, polling: null, cuePage: 1 };

document.addEventListener('DOMContentLoaded', () => {
  bindUI(); loadSystem(); loadOutput(); loadJobs();
  state.polling = setInterval(loadJobs, 2500);
});

function bindUI() {
  $('#chooseVideo').onclick = chooseVideos;
  $('#addFolder').onclick = addFolder;
  $('#startDub').onclick = startDub;
  $('#changeFolder').onclick = changeFolder;
  $('#newJob').onclick = showCreate;
  $('#trashAll').onclick = () => trash(state.jobs.filter(job => job.can_trash));
  $('#backButton').onclick = showCreate;
  $('#mobileJobs').onclick = () => $('#rail').classList.toggle('open');
  $('#pauseButton').onclick = () => control('pause');
  $('#cancelButton').onclick = () => control('cancel');
  $('#resumeButton').onclick = () => control('resume');
  $('#approveButton').onclick = () => reviewStep('approve');
  $('#rejectButton').onclick = () => { if (confirm('Reject this dub? The pending video goes to the Recycle Bin.')) reviewStep('reject'); };
  $('#undoButton').onclick = () => reviewStep('undo');
  $('#confirmButton').onclick = () => reviewStep('confirm', { permanent: Boolean(state.activeJob?.review?.original_permanent) });
  $('#captionChoice').onchange = showCaptions;
  $('#player').onloadedmetadata = showCaptions;    // the browser may have switched on another track by itself
}

async function loadSystem() {
  try {
    const info = await api('/api/system');
    const separationReady = info.separator_ready && info.roformer_ready && info.recovery_ready;
    const intelligenceReady = info.asr_ready && info.asr_escalation_ready && info.aligner_ready
      && info.adapter_ready && info.translation_qc_ready && info.diarization_ready && info.visual_speaker_ready && info.tts_fallback_ready;
    const ready = info.ffmpeg && info.ffprobe && info.cuda && info.model_ready
      && info.whisper_ready && intelligenceReady && separationReady;
    const safety = info.gpu_safety || {};
    const unsafe = ['unsafe', 'canary'].includes(safety.status);
    const label = unsafe ? `${info.gpu} · checking GPU recovery before continuing`
      : safety.status === 'active' ? `${info.gpu} · protected GPU stage running`
        : ready ? `${info.gpu} · ready` : `${info.gpu} · setup needs attention`;
    $('#systemState').classList.toggle('warning', !ready || unsafe);
    $('#systemState').querySelector('span').textContent = label;
  } catch { $('#systemState').querySelector('span').textContent = 'Local service unavailable'; }
}

function showSelection() {
  const { videos } = state;
  $('#selection').classList.toggle('hidden', !videos.length);
  $('#selection').innerHTML = videos.map((video, index) => `<div class="selection"><div class="file-icon">▶</div><div><strong>${escapeHtml(video.name)}</strong><span>${formatBytes(video.size)}</span><span class="${video.has_subtitles ? '' : 'missing'}">${video.has_subtitles ? escapeHtml(video.subtitles) : `No subtitles found, so it cannot be dubbed. This file must be beside the video: ${escapeHtml(video.subtitles)}`}</span></div><button data-index="${index}" aria-label="Remove ${escapeHtml(video.name)}">×</button></div>`).join('');
  $('#selection').querySelectorAll('button').forEach(button => button.onclick = () => {
    state.videos.splice(Number(button.dataset.index), 1);
    $('#audioTrackRow').classList.add('hidden'); $('#audioTrack').innerHTML = '';
    showSelection();
    if (state.videos.length) probePicked().catch(error => toast(error.message));
  });
  const ready = videos.filter(video => video.has_subtitles).length;
  $('#startDub').disabled = !ready;
  $('#startDub').firstChild.textContent = ready > 1 ? `Dub ${ready} videos ` : 'Dub the video ';
}

function options() {
  const glossary = Object.fromEntries($('#glossary').value.split(/\r?\n/).map(line => line.split(/\s*=\s*/, 2)).filter(parts => parts.length === 2 && parts[0] && parts[1]));
  return {
    source_language: 'auto', target_language: $('#targetLanguage').value || 'Chinese', subtitle_mode: 'sidecar',
    audio_mode: 'separate', engine: 'indextts', emotion_mode: 'auto',
    mastering_preset: 'broadcast',
    audio_stream_index: $('#audioTrack').value === '' ? null : Number($('#audioTrack').value), glossary,
    allow_same_language: $('#allowSameLanguage').checked
  };
}

async function pick(kind) {
  return api('/api/pick', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind }) });
}

async function chooseVideos() {
  try {
    const { files } = await pick('video');
    if (!files.length) return;
    state.videos = files;
    showSelection(); await probePicked();
  } catch (error) { toast(error.message); }
}

function queueVideo(video, jobOptions) {
  return api('/api/jobs/local', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: video.path, options: jobOptions }) });
}

async function startDub() {
  const button = $('#startDub'); button.disabled = true;
  try {
    let job; const ready = state.videos.filter(video => video.has_subtitles), several = state.videos.length > 1;
    for (const video of ready) {
      const jobOptions = options();
      // The track picker describes the first file, so a batch chooses its tracks automatically.
      if (several) jobOptions.audio_stream_index = null;
      job = await queueVideo(video, jobOptions);
      // Forget each one as it is queued, so trying again after an error does not queue it twice.
      state.videos = state.videos.filter(item => item !== video);
    }
    $('#audioTrackRow').classList.add('hidden'); $('#audioTrack').innerHTML = '';
    const left = state.videos.length;
    state.activeId = job.id; showJob(job); await loadJobs(); toast(`${ready.length} video${ready.length === 1 ? '' : 's'} queued.${left ? ` ${left} without subtitles left out.` : ''}`);
  } catch (error) { toast(error.message); }
  showSelection();
}

async function addFolder() {
  const button = $('#addFolder'), label = button.textContent; button.disabled = true; button.textContent = 'Looking for videos…';
  try {
    const { files, left_out: leftOut, cancelled } = await pick('batch');
    if (cancelled) return;
    const others = Object.entries(leftOut).map(([why, count]) => `${count} ${why}`).join(', ');
    if (!files.length) return toast(`Nothing to add from this folder${others ? `: ${others}` : ', it has no videos'}.`);
    if (!confirm(`Add ${files.length} video${files.length === 1 ? '' : 's'} to the queue?${others ? `\n\nLeft out: ${others}.` : ''}\n\nFirst: ${files[0].name}\nLast: ${files[files.length - 1].name}`)) return;
    const refused = [], jobOptions = { ...options(), audio_stream_index: null };
    for (const [index, video] of files.entries()) {
      button.textContent = `Adding ${index + 1} of ${files.length}…`;
      // One unusable file must not keep the rest out of the queue.
      try { await queueVideo(video, jobOptions); } catch (error) { refused.push(`${video.name}: ${error.message}`); }
    }
    await loadJobs();
    if (refused.length) alert(`${files.length - refused.length} of ${files.length} videos queued. Not added:\n\n${refused.join('\n')}`);
    else toast(`${files.length} video${files.length === 1 ? '' : 's'} queued.`);
  } catch (error) { toast(error.message); }
  finally { button.disabled = !state.canBrowse; button.textContent = label; }
}

async function loadOutput() {
  try {
    const output = await api('/api/output');
    state.canBrowse = output.can_browse;
    showFolder(output.folder);
    $('#changeFolder').classList.toggle('hidden', !output.can_browse);
    if (!output.can_browse) $('#picker p').textContent = 'Files can only be chosen in a browser on the PC that runs Dubline';
    $('#chooseVideo').disabled = $('#addFolder').disabled = !output.can_browse;
  } catch { /* The system status line already reports a missing service. */ }
}

function showFolder(folder) { $('#outputFolder').innerHTML = escapeHtml(folder).replace(/[\\/]/g, '$&<wbr>'); }

async function changeFolder(event) {
  event.preventDefault();
  try {
    const { folder } = await pick('folder');
    showFolder(folder);
  } catch (error) { toast(error.message); }
}

async function probePicked() {
  const { path } = state.videos[0];
  const info = await api('/api/media/probe', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path }) });
  const tracks = info.audio_streams || [], select = $('#audioTrack');
  select.innerHTML = tracks.map(track => `<option value="${track.index}">${escapeHtml(`${track.ordinal + 1}. ${track.title} · ${track.language} · ${track.channels}ch ${track.codec}`)}</option>`).join('');
  $('#audioTrackRow').classList.toggle('hidden', tracks.length < 2);
  const preferred = tracks.find(track => track.default && !/commentary|description/i.test(track.title)) || tracks[0];
  if (preferred) select.value = String(preferred.index);
}

async function loadJobs() {
  try {
    state.jobs = await api('/api/jobs'); renderJobList();
    if (state.activeId) {
      const summary = state.jobs.find(job => job.id === state.activeId);
      if (summary) {
        const stale = !state.activeJob || state.activeJob.id !== summary.id
          || state.activeJob.cue_revision !== summary.cue_revision
          || state.activeJob.log_revision !== summary.log_revision;
        if (stale) state.activeJob = await api(`/api/jobs/${summary.id}`);
        else state.activeJob = { ...state.activeJob, ...summary, cues: state.activeJob.cues, logs: state.activeJob.logs };
        renderJob(state.activeJob);
      }
    }
  } catch { /* The next poll will recover. */ }
}

function renderJobList() {
  const list = $('#jobList');
  $('#trashAll').classList.toggle('hidden', !state.jobs.some(job => job.can_trash));
  if (!state.jobs.length) { list.innerHTML = '<div class="list-empty">No projects yet</div>'; return; }
  list.innerHTML = state.jobs.map(job => { const mark = ({ added: '✓', rejected: '×', pending: '●', merged: '●' })[job.review?.state] || (['complete', 'needs_review'].includes(job.status) ? '✓' : '▶'); return `<div class="job-row ${job.can_trash ? 'can-trash' : ''}"><button class="job-item ${job.id === state.activeId ? 'active' : ''}" data-id="${job.id}" title="${escapeHtml(job.filename)}"><span class="job-thumb">${mark}</span><span><strong>${escapeHtml(job.filename)}</strong><small>${labelStatus(job)} · ${relativeTime(job.updated_at)}</small></span><i style="--p:${Number(job.progress) || 0}"></i></button>${job.can_trash ? `<button class="trash-button" data-trash="${job.id}" title="Trash this run" aria-label="Trash ${escapeHtml(job.filename)}">${$('#trashAll').innerHTML}</button>` : ''}</div>`; }).join('');
  list.querySelectorAll('[data-trash]').forEach(button => button.onclick = () => trash(state.jobs.filter(job => job.id === button.dataset.trash)));
  list.querySelectorAll('.job-item').forEach(button => button.onclick = async () => {
    state.activeId = button.dataset.id;
    try { state.activeJob = await api(`/api/jobs/${state.activeId}`); showJob(state.activeJob); }
    catch (error) { toast(error.message); }
    $('#rail').classList.remove('open');
  });
}

async function trash(jobs) {
  if (!jobs.length || state.trashing) return;
  const counts = {};
  jobs.forEach(job => { counts[labelStatus(job)] = (counts[labelStatus(job)] || 0) + 1; });
  const what = jobs.length === 1 ? `Trash this run?\n\n${jobs[0].filename}\n${labelStatus(jobs[0])}`
    : `Trash ${jobs.length} runs?\n\n${Object.entries(counts).map(([label, count]) => `${label}: ${count}`).join('\n')}`;
  if (!confirm(`${what}\n\nWorking files and logs on this PC are deleted permanently. Your own videos and subtitles are not touched, and dubs already added to them stay.${jobs.some(job => job.status === 'error') ? ' A failed run can no longer be resumed.' : ''}`)) return;
  state.trashing = true;
  const problems = [];
  try {
    if (jobs.some(job => job.id === state.activeId)) showCreate();
    for (const [index, job] of jobs.entries()) {
      if (jobs.length > 1) toast(`Trashing ${index + 1} of ${jobs.length}…`);
      try { await api(`/api/jobs/${job.id}`, { method: 'DELETE' }); } catch (error) { problems.push(error.message); }
    }
  } finally { state.trashing = false; }
  await loadJobs();
  if (problems.length) alert(`${jobs.length - problems.length} of ${jobs.length} trashed.\n\n${problems.join('\n')}`);
  else toast(`${jobs.length} run${jobs.length === 1 ? '' : 's'} trashed.`);
}

function showCreate() {
  state.activeId = null; state.activeJob = null; stopPlayer(); $('#jobView').classList.add('hidden'); $('#createView').classList.remove('hidden'); renderJobList();
}

function showJob(job) {
  state.activeJob = job; $('#createView').classList.add('hidden'); $('#jobView').classList.remove('hidden'); renderJob(job); renderJobList();
}

function renderJob(job) {
  if (!job) return;
  const progress = Math.max(0, Math.min(100, Number(job.progress) || 0));
  const complete = ['complete', 'needs_review'].includes(job.status), failed = job.status === 'error';
  $('#jobTitle').textContent = job.filename;
  $('#jobStatus').textContent = labelStatus(job).toUpperCase();
  $('#jobStatus').className = `kicker status-${job.status}`;
  $('#jobStage').textContent = job.stage || 'Queued';
  $('#jobPercent').textContent = `${Math.round(progress)}%`;
  const running = job.status === 'processing' && job.active_run_started_at, now = Date.now() / 1000;
  const elapsed = Number(job.active_processing_seconds || 0) + (running ? now - Number(job.active_run_started_at) : 0);
  // Pauses count for neither: a paused project keeps the time that was left.
  const left = running ? Number(job.eta?.finishes_at) - now : Number(job.eta?.remaining_seconds);
  $('#etaLabel').textContent = !elapsed ? (job.status === 'queued' ? 'Waiting for the single local GPU worker' : '')
    : `${formatTime(elapsed)} elapsed${['processing', 'paused', 'queued'].includes(job.status) && job.eta?.finishes_at ? ` · ${formatLeft(left)}` : ''}`;
  $('#progressBar').style.width = `${progress}%`;
  $('#progressRing').style.setProperty('--progress', `${progress * 3.6}deg`);
  $('#jobMeta').textContent = job.media ? `${job.media.video_codec?.toUpperCase() || job.media.media_kind?.toUpperCase() || 'MEDIA'} · ${formatTime(job.media.duration)} · processed locally` : 'Preparing source details';
  document.querySelectorAll('.pipeline-steps span').forEach(step => step.classList.toggle('done', Number(job.milestone ?? progress) >= Number(step.dataset.at)));
  $('#cueSource').textContent = job.cue_source || 'Detecting…';
  $('#lineCount').textContent = (job.cues?.length || job.cue_count) ? (job.cues?.length || job.cue_count).toLocaleString() : '—';
  $('#runtime').textContent = job.media ? formatTime(job.media.duration) : '—';
  $('#dimensions').textContent = job.media?.width ? `${job.media.width} × ${job.media.height}` : '—';
  renderCues(job.cues || []);
  $('#logList').innerHTML = (job.logs || []).map(item => `<p>${escapeHtml(item)}</p>`).join('') || '<p>No notes yet.</p>';
  for (const part of ['.progress-card', '#metrics', '#progressRing']) $(part).classList.toggle('hidden', complete);
  renderReview(job, complete);
  $('#errorBanner').classList.toggle('hidden', !failed);
  $('#pauseButton').classList.toggle('hidden', !['processing', 'queued'].includes(job.status));
  $('#cancelButton').classList.toggle('hidden', !['processing', 'queued', 'paused', 'uploading', 'awaiting_selection'].includes(job.status));
  if (failed) $('#errorText').textContent = job.error || 'An unknown error occurred.';
}

function renderReview(job, complete) {
  const review = job.review || {}, state_ = review.state, watching = complete && ['pending', 'merging', 'merged'].includes(state_);
  $('#reviewCard').classList.toggle('hidden', !complete);
  if (!complete) return stopPlayer();
  if (watching) startPlayer(job); else stopPlayer();
  $('#player').classList.toggle('hidden', !watching); $('#captionPicker').classList.toggle('hidden', !watching);
  const [label, title, note] = {
    pending: ['PENDING', 'Watch the dub', 'Approving converts this dub to your original\'s audio format and adds it and its subtitles to a copy of your original video. You confirm once more before anything is deleted.'],
    merging: ['ADDING TO THE ORIGINAL', 'Making and checking the new file', 'Your original is not touched while this runs.'],
    merged: ['ONE LAST STEP', 'The new file passed every check', deletionNote(review)],
    added: ['DONE', 'The dub is part of your original video', ''],
    rejected: ['REJECTED', 'This dub was rejected', ''],
  }[state_] || ['FINISHED', 'Finished before reviews were added', 'This video was made by an earlier version, so there is nothing to approve here.'];
  $('#reviewLabel').textContent = label; $('#reviewTitle').textContent = title; $('#reviewNote').textContent = note;
  $('#mergeProgress').classList.toggle('hidden', state_ !== 'merging');
  $('#mergeBar').style.width = `${Number(review.progress) || 0}%`;
  $('#mergeStep').textContent = `${review.step || ''} · ${Math.round(Number(review.progress) || 0)}%`;
  const checks = ['pending', 'merged'].includes(state_) ? (review.checks || []) : [];
  $('#reviewChecks').classList.toggle('hidden', !checks.length);
  $('#reviewChecks').innerHTML = checks.map(check => `<li class="${check.passed ? '' : 'failed'}">${check.passed ? '✓' : '×'} ${escapeHtml(check.name)}</li>`).join('');
  const problems = [review.error, review.note, job.delivery_error && `Not saved to the output folder: ${job.delivery_error}`,
  ...(watching ? (job.qc?.failures || []).map(item => `File check: ${item}`) : [])].filter(Boolean);
  $('#reviewError').classList.toggle('hidden', !problems.length); $('#reviewError').textContent = problems.join('\n');
  $('#savedTo').textContent = job.delivered_to && state_ !== 'rejected' && state_ !== 'merged' ? `Saved in ${job.delivered_to}` : '';
  for (const [button, shown] of [['approve', state_ === 'pending'], ['reject', state_ === 'pending'], ['confirm', state_ === 'merged'], ['undo', state_ === 'merged']])
    $(`#${button}Button`).classList.toggle('hidden', !shown);
  $('#confirmButton').textContent = review.original_permanent ? 'Permanently delete the old original' : 'Delete the old original and finish';
  for (const kind of ['srt', 'csv', 'mix', 'dialogue']) $(`#${kind}Export`).href = `/api/jobs/${job.id}/export/${kind}`;
}

function deletionNote(review) {
  const name = path => String(path).split(/[\\/]/).pop();
  return [`Folder: ${String(review.original).slice(0, -name(review.original).length)}`,
  `Old original (${formatBytes(review.original_size)}): ${review.original_permanent ? 'DELETED PERMANENTLY. Its drive has no Recycle Bin, so this cannot be undone.' : 'moved to the Recycle Bin.'}`,
  `New file (${formatBytes(review.merged_size)}): takes its place as ${name(review.target)}`,
  `Pending video: ${review.pending_permanent ? 'stays in the output folder, because its drive has no Recycle Bin.' : 'moved to the Recycle Bin.'}`].join('\n\n');
}

function startPlayer(job) {
  if (state.playing === job.id) return;           // the page refreshes every few seconds; the video must not
  state.playing = job.id;
  const player = $('#player'), captions = job.captions || [];
  player.innerHTML = captions.map(item => `<track kind="subtitles" srclang="zh" label="${escapeHtml(item.name)}" src="/api/jobs/${job.id}/captions/${item.kind}">`).join('');
  player.src = `/api/jobs/${job.id}/preview`;
  $('#captionChoice').innerHTML = captions.map(item => `<option>${escapeHtml(item.name)}</option>`).join('') + '<option value="">Off</option>';
  showCaptions();
}

function showCaptions() {
  for (const track of $('#player').textTracks) track.mode = track.label === $('#captionChoice').value ? 'showing' : 'disabled';
}

function stopPlayer() {
  if (!state.playing) return;
  state.playing = null;
  const player = $('#player'); player.pause(); player.removeAttribute('src'); player.innerHTML = ''; player.load();
}

async function reviewStep(step, body) {
  const buttons = document.querySelectorAll('.review-actions button'); buttons.forEach(button => button.disabled = true);
  // Let go of the preview first, so Windows can remove it.
  if (step === 'reject' || step === 'confirm') stopPlayer();
  try {
    const job = await api(`/api/jobs/${state.activeId}/review/${step}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    state.activeJob = job; renderJob(job); await loadJobs();
  } catch (error) { toast(error.message); renderJob(state.activeJob); }
  buttons.forEach(button => button.disabled = false);
}

function renderCues(cues) {
  const list = $('#cueList');
  if (!cues.length) { list.innerHTML = '<div class="cue-empty">Lines will appear after dialogue analysis.</div>'; return; }
  const visible = cues.slice(0, state.cuePage * 500);
  list.innerHTML = visible.map(cue => { const voice = cue.speaker_id == null ? 'Identifying…' : (cue.speaker || 'Uncertain voice'); return `<div class="cue-row"><time>${formatCueTime(cue.start)}<small>${formatCueTime(cue.end)}</small></time><div><strong>${escapeHtml((cue.nonverbal_filler ? cue.source : cue.english) || '')}</strong><span>${escapeHtml(cue.nonverbal_filler ? 'Original audio kept' : (cue.source || ''))}</span></div><span class="voice-name"><i>${cue.speaker_id == null ? '…' : initials(voice)}</i>${escapeHtml(voice)}</span><span class="cue-state ${cue.status}">${['complete', 'voiced', 'preserved', 'needs_review'].includes(cue.status) ? '✓ Voiced' : 'Waiting'}</span></div>`; }).join('') + (visible.length < cues.length ? `<button class="cue-more">Show the next ${Math.min(500, cues.length - visible.length)} lines</button>` : '');
  const more = list.querySelector('.cue-more'); if (more) more.onclick = () => { state.cuePage += 1; renderCues(cues); };
}

async function control(action) {
  if (!state.activeId) return;
  try { const job = await api(`/api/jobs/${state.activeId}/control/${action}`, { method: 'POST' }); state.activeJob = job; renderJob(job); }
  catch (error) { toast(error.message); }
}

async function api(url, options) {
  const response = await fetch(url, options); const data = await response.json();
  if (!response.ok) throw new Error(data.detail || 'The local service could not complete that request.');
  return data;
}

function labelStatus(job) {
  const review = ({ pending: 'Pending', merging: 'Adding to original', merged: 'Confirm deletion', added: 'Added to original', rejected: 'Rejected' })[job.review?.state];
  if (job.status === 'complete' && review) return review;
  return ({ uploading: 'Uploading', queued: 'Queued', processing: 'Dubbing', paused: 'Paused', cancelled: 'Cancelled', complete: 'Finished', needs_review: 'Finished', error: 'Needs attention' })[job.status] || job.status;
}
function formatBytes(bytes = 0) { if (!bytes) return '0 B'; const units = ['B', 'KB', 'MB', 'GB', 'TB'], i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024))); return `${(bytes / 1024 ** i).toFixed(i ? 1 : 0)} ${units[i]}`; }
function formatTime(seconds = 0) { const h = Math.floor(seconds / 3600), m = Math.floor(seconds % 3600 / 60), s = Math.floor(seconds % 60); return h ? `${h}h ${m}m` : `${m}:${String(s).padStart(2, '0')}`; }
function formatLeft(seconds) { const minutes = Math.round(seconds / 60); return minutes < 1 ? 'less than a minute left' : `about ${minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)}h ${minutes % 60}m`} left`; }
function formatCueTime(seconds = 0) { const h = Math.floor(seconds / 3600), m = Math.floor(seconds % 3600 / 60), s = Math.floor(seconds % 60); return h ? `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}` : `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`; }
function relativeTime(ts) { const delta = Math.max(0, Date.now() / 1000 - ts); if (delta < 60) return 'now'; if (delta < 3600) return `${Math.floor(delta / 60)}m ago`; if (delta < 86400) return `${Math.floor(delta / 3600)}h ago`; return `${Math.floor(delta / 86400)}d ago`; }
function initials(text = 'Voice') { return text.split(/\s+/).map(x => x[0]).join('').slice(0, 2).toUpperCase(); }
function escapeHtml(value = '') { return String(value).replace(/[&<>'"]/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[char])); }
function toast(message) { const el = $('#toast'); el.textContent = message; el.classList.remove('hidden'); clearTimeout(toast.timer); toast.timer = setTimeout(() => el.classList.add('hidden'), 4500); }
