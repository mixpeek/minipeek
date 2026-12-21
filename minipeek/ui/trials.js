// Extractor experiments use the same list, follow mode and local namespace as explore.
function showExtractorTrial(r) {
  const root = $('#exp'), prior = root.querySelector('.trial');
  if (prior?.dataset.run === r.id && prior.dataset.tick === String(r.progress.length)) return;
  const snapshot = prior?.dataset.run === r.id ? prior.dataset : {};
  const candidates = Object.entries(r.candidates);
  const base = candidates[0]?.[1], chosen = r.candidates[r.winner];
  const label = r.metric === 'ndcg10' ? 'NDCG@10' : r.metric.toUpperCase() + '@' + r.k;
  const score = result => result?.overall[r.metric];
  const ref = score(base?.heldout), held = score(chosen?.heldout);
  const delta = held == null || ref == null ? null : held - ref;
  const matches = r.replay?.queries.filter(q => q.same).length;
  const latest = new Map(r.progress.map(e => [e.phase, e]));
  const phases = ['Dataset', 'Iterations', 'Held-out', 'Cloud plan', 'Deploy', 'Replay'];
  if (latest.has('Registry')) phases.splice(3, 0, 'Registry');
  const stage = r.progress[r.progress.length - 1];
  const time = stamp => new Date(stamp).toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'medium'});
  const status = {matched: 'Cloud matched', planned: 'Plan ready', local: r.registry?.status === 'approved' ? 'Registry approved' : 'Local checks passed',
    running: 'In progress', failed: 'Failed', mismatch: 'Replay mismatch', 'kept baseline': 'Baseline kept'};
  const panel = document.createElement('div');
  panel.className = 'trial';
  panel.dataset.run = r.id;
  panel.dataset.tick = r.progress.length;
  const stat = (title, value, note) => `<div><small>${esc(title)}</small><strong>${esc(value)}</strong>${esc(note)}</div>`;
  const timeline = phases.map(p => {
    const state = latest.get(p)?.state || 'pending';
    const tick = {running: '●', complete: '✓', stopped: '–', failed: '!'}[state] || '';
    return `<li data-state="${esc(state)}" title="${esc(state)}"><i>${tick}</i>${esc(p)}</li>`;
  }).join('');
  panel.innerHTML = `<div class="trial-top"><div><small>EXTRACTOR EXPERIMENT</small><h2>${esc(r.goal)}</h2>
    <div class="muted">${esc(r.dataset_name)} · ${esc(time(r.created_at))}</div></div>
    <b class="trial-status" data-state="${esc(stage.state)}">${esc(status[r.status] || r.status)}</b></div>
    <ol class="trial-flow" aria-label="Lifecycle">${timeline}</ol>
    <div class="trial-stats">
      ${stat('Iterations', candidates.length, (r.queries - r.heldout_count) + ' tuning cases')}
      ${stat('Held-out ' + label, f3(held), 'Target ≥ ' + f3(r.minimum))}
      ${stat('Change vs baseline', delta == null ? '–' : (delta > 0 ? '+' : '') + f3(delta), r.heldout_count + ' held-out cases')}
      ${stat('Cloud replay', matches == null ? '–' : matches + ' / ' + r.replay.queries.length,
        r.revision ? 'Manifest revision ' + r.revision : 'No revision recorded')}
    </div>
    <div class="trial-note">${esc(r.decision || 'Evaluating candidates')}${stage.note && stage.note !== r.decision ? ' · ' + esc(stage.note) : ''}</div>
    <div class="trial-label"><h3>Iteration history</h3><span class="muted">Select an iteration to inspect its results</span></div>
    <div class="trial-scroll"><table><thead><tr><th>Change</th><th>Tuning ${esc(label)}</th><th>Held out</th><th>p95 query</th></tr></thead>
    <tbody>${candidates.map(([name, item], i) => {
      const n = score(item.tuning);
      return `<tr><td><button type="button" data-it="${i}"><span>${String(i + 1).padStart(2, '0')}</span> ${esc(item.change)}
          ${name === r.winner ? '<b>Selected</b>' : i === 0 ? '<small>Baseline</small>' : ''}</button></td>
        <td>${item.error ? esc(item.error) : `<div class="trial-meter"><meter min="0" max="1" value="${Number(n || 0)}"></meter>${f3(n)}</div>`}</td>
        <td>${f3(score(item.heldout))}</td><td>${item.tuning ? Number(item.tuning.overall.p95_ms).toFixed(1) + ' ms' : '–'}</td></tr>`;
    }).join('')}</tbody></table></div>
    <div class="trial-detail"></div>
    <details class="trial-log"><summary>Lifecycle log · ${r.progress.length} updates</summary>
    ${[...r.progress].reverse().map(e => `<p><time>${esc(time(e.at))}</time><b>${esc(e.phase)}</b> · ${esc(e.state)} ${esc(e.note)}</p>`).join('')}
    <p>Dataset SHA-256 <code>${esc(r.dataset_sha256)}</code></p></details>`;
  root.replaceChildren(panel);
  const detail = panel.querySelector('.trial-detail');
  function inspect(i, split, misses) {
    if (!candidates[i]) return;
    const [name, item] = candidates[i];
    const winner = name === r.winner;
    split = item[split] ? split : item.heldout ? 'heldout' : 'tuning';
    panel.dataset.selected = i; panel.dataset.split = split; panel.dataset.misses = misses ? 'yes' : '';
    panel.querySelectorAll('[data-it]').forEach(btn => btn.setAttribute('aria-pressed', String(+btn.dataset.it === i)));
    const evaluation = item[split];
    const replay = new Map((winner && split === 'heldout' ? r.replay?.queries || [] : []).map(q => [q.query_id, q]));
    const rows = evaluation?.queries || [];
    const filtered = rows.filter(q => !misses || q[r.metric] < 1 || replay.get(q.query_id)?.same === false);
    detail.innerHTML = `<div class="trial-label"><h3>Iteration ${i + 1} · ${esc(item.change)}</h3>
      <div class="trial-btns"><button class="ghost" data-open>Open in Designer ↗</button></div></div>
      <div class="trial-meta"><code>${esc(name)}</code> · <span title="${esc(item.manifest_sha256)}">Manifest ${esc(item.manifest_sha256.slice(0,12))}</span>
        · ${esc(time(item.started))}</div>
      <div class="trial-controls"><div>${['tuning','heldout'].map(s =>
        `<button data-split="${s}" aria-pressed="${split === s}" ${item[s] ? '' : 'disabled'}>${s === 'tuning' ? 'Tuning' : 'Held out'} (${item[s]?.queries.length || 0})</button>`).join('')}</div>
        <label><input type="checkbox" ${misses ? 'checked' : ''}> Misses only</label></div>
      <div class="trial-scroll"><table><thead><tr><th>Case</th><th>Expected</th><th>Returned</th><th>Precision</th><th>Recall</th><th>${esc(label)}</th><th>Cloud</th></tr></thead><tbody>
      ${filtered.map(q => {
        const pair = replay.get(q.query_id);
        return `<tr><td>${esc(q.query_id)}</td><td>${esc(q.relevant)}</td><td>${esc(q.returned)}</td><td>${f3(q.precision)}</td>
          <td>${f3(q.recall)}</td><td>${f3(q[r.metric])}</td><td class="${pair ? pair.same ? 'same' : 'diff' : ''}">${pair ? pair.same ? 'Matched' : esc(pair.error || 'Different') : '–'}</td></tr>`;
      }).join('')}</tbody></table></div>
      ${filtered.length ? '' : '<p class="muted">' + esc(item.error || (evaluation ? 'No misses in this split.' : 'Awaiting scores.')) + '</p>'}`;
    detail.querySelectorAll('[data-split]').forEach(b => b.onclick = () => inspect(i, b.dataset.split, misses));
    detail.querySelector('input').onchange = e => inspect(i, split, e.target.checked);
    detail.querySelector('[data-open]').onclick = async () => {
      await loadNamespaces(name);
      if (NS !== name) { detail.querySelector('[data-open]').textContent = 'Namespace unavailable'; return; }
      follow(); yaml.value = await api('GET', '/v1/manifest/export?seed=false'); gutter();
      location.hash = '#/designer'; await drawGraph();
    };
  }
  panel.querySelectorAll('[data-it]').forEach(btn => btn.onclick = () => inspect(+btn.dataset.it));
  let index = snapshot.selected == null ? candidates.findIndex(([id]) => id === r.winner) : +snapshot.selected;
  if (index < 0) index = candidates.length - 1;
  inspect(index, snapshot.split, snapshot.misses === 'yes');
}

// A worker can update a group while individual experiments are still being scored.
function showExtractorProgress(r) {
  const root = $('#exp'), prior = root.querySelector('.trial');
  if (prior?.dataset.run === r.id && prior.dataset.tick === r.updated_at) return;
  const tasks = Object.entries(r.candidates);
  const states = [...new Set(tasks.map(([, task]) => task.status))].sort();
  const previous = prior?.dataset.run === r.id ? prior : null;
  const open = new Set([...previous?.querySelectorAll('details[open]') || []].map(row => row.dataset.task));
  const panel = document.createElement('div');
  panel.className = 'trial progress-view'; panel.dataset.run = r.id; panel.dataset.tick = r.updated_at;
  const count = state => tasks.filter(([, t]) => t.status === state).length;
  const num = (v, label) => `<div><small>${esc(label)}</small><strong>${v}</strong></div>`;
  const date = value => value ? esc(new Date(value).toLocaleString()) : '';
  panel.innerHTML = `<div class="trial-top"><div><small>EXTRACTOR PROGRESS</small><h2>${esc(r.goal)}</h2>
    <div class="muted">Updated ${date(r.updated_at)}</div></div></div>
    <div class="trial-stats">${num(tasks.length, 'Total')}${num(count('running'), 'Running')}
      ${num(count('blocked'), 'Blocked')}${num(count('verified'), 'Verified')}</div>
    <div class="trial-controls"><input type="search" placeholder="Find a task" aria-label="Find a task">
      <select aria-label="Filter by status"><option value="">All states</option>${states.map(s =>
        `<option value="${esc(s)}">${esc(s.replaceAll('_',' '))} (${count(s)})</option>`).join('')}</select>
      <span class="muted" aria-live="polite"></span></div><div class="trial-items"></div>`;
  const field = panel.querySelector('input'), filter = panel.querySelector('select'), list = panel.querySelector('.trial-items');
  const focus = previous?.querySelector('input') === document.activeElement;
  field.value = previous?.querySelector('input')?.value || '';
  const state = previous?.querySelector('select')?.value;
  if (states.includes(state)) filter.value = state;
  function render() {
    const term = field.value.trim().toLowerCase();
    const results = tasks.filter(([id, t]) => (!filter.value || t.status === filter.value) &&
      (!term || [id, t.name].some(value => String(value).toLowerCase().includes(term))));
    panel.querySelector('[aria-live]').textContent = results.length + ' of ' + tasks.length;
    list.innerHTML = results.map(([id, t]) => {
      const latest = [...t.history].reverse().find(e => e.after != null);
      const badge = {running: 'running', verified: 'complete', blocked: 'failed'}[t.status] || 'pending';
      const link = t.experiment && /^[a-zA-Z0-9_-]+$/.test(t.experiment) ?
        `<a href="#/explore/${esc(t.experiment)}">Inspect experiment →</a>` : '';
      return `<details data-task="${esc(id)}" ${open.has(id) || (!previous && (tasks.length === 1 || t.status === 'running')) ? 'open' : ''}>
        <summary><span><b>${esc(t.name || id)}</b><code>${esc(id)}</code></span>
        <span>${latest ? esc([latest.metric, latest.after, latest.basis].filter(v => v != null).join(' · ')) : 'Unscored'}</span>
        <span data-state="${badge}">${esc(t.status.replaceAll('_',' '))}</span></summary>
        <div class="task-history">${t.blocker ? `<p>${esc(t.blocker)}</p>` : ''}${link}
        ${[...t.history].reverse().map(e => `<article><time>${date(e.at)}</time> · ${esc(e.kind)} · ${esc(e.run)}
          ${e.after != null ? `<h4>${esc(e.metric)} · ${e.before != null ? esc(e.before) + ' → ' : ''}${esc(e.after)} ${esc(e.basis)}</h4>` : ''}
          <div>${esc(e.change)}</div></article>`).join('') || '<p class="muted">No iteration recorded yet.</p>'}</div></details>`;
    }).join('') || '<p class="muted">No matching tasks.</p>';
  }
  list.addEventListener('toggle', e => {
    const row = e.target;
    if (row.open) open.add(row.dataset.task); else open.delete(row.dataset.task);
  }, true);
  field.oninput = filter.onchange = render;
  render(); root.replaceChildren(panel);
  if (focus) field.focus();
}
