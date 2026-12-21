// The annotate page. The task (from `minipeek annotate TASK.yaml`, or ?ns=&bucket= in the URL) names the objects and
// the label set. Each object's labels are one Mixpeek annotation: POST /v1/annotations the first time, PATCH after,
// label "labelled", metadata.task the dataset, payload {spans, values, text, length}.
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const S = {t: null, i: 0, rec: {}, label: null, sel: -1, pend: null};
const fmt = x => x == null ? '' : (+x).toFixed(2);
const media = () => $('player').querySelector('video, audio');
const cur = () => S.t.objects[S.i];
const rec = () => S.rec[cur().id];

async function call(method, path, body) {
  const r = await fetch(path, {method, headers: {'Content-Type': 'application/json', 'X-Namespace': S.t.namespace},
    body: body === undefined ? undefined : JSON.stringify(body)});
  if (!r.ok) throw new Error(r.status + ' ' + await r.text());
  return r.json();
}

async function load() {
  const r = await fetch('/ui/annotate/task' + location.search);
  if (!r.ok) { $('player').innerHTML = `<p class="warn">${esc(await r.text())}</p>`; return; }
  S.t = await r.json();
  S.label = S.t.labels[0] || null;
  $('title').textContent = `${S.t.dataset} · labelling as ${S.t.by}`;
  $('instr').textContent = S.t.instructions || '';
  for (const o of S.t.objects) S.rec[o.id] = {ann: null, spans: [], values: {}, text: '', length: null, dirty: false};
  try {  // labels saved earlier by this person: the latest per object
    const got = await call('POST', '/v1/annotations/list', {label: 'labelled', limit: 100000});
    for (const a of (got.results || []).reverse()) {
      const st = S.rec[a.document_id];
      if (!st || a.actor_id !== S.t.by || (a.metadata || {}).task !== S.t.dataset) continue;
      const p = a.payload || {};
      Object.assign(st, {ann: a, spans: p.spans || [], values: p.values || {}, text: p.text || '', length: p.length ?? null});
    }
  } catch (e) { $('msg').textContent = 'could not read earlier labels: ' + e.message; }
  const first = S.t.objects.findIndex(o => !S.rec[o.id].ann);
  S.i = first < 0 ? 0 : first;
  show();
}

function show() {
  const o = cur(), st = rec();
  S.sel = -1; S.pend = null;
  $('oid').textContent = o.id;
  $('okind').textContent = o.kind;
  const p = $('player');
  if (o.kind === 'video' || o.kind === 'audio') {
    p.innerHTML = `<${o.kind} src="${esc(o.url)}" controls preload="metadata"></${o.kind}>`;
    const m = media();
    m.onloadedmetadata = () => { if (isFinite(m.duration)) st.length = m.duration; if (o.start != null) m.currentTime = o.start; drawBar(); };
    m.ontimeupdate = drawBar;
  } else if (o.kind === 'image') {
    p.innerHTML = `<img src="${esc(o.url)}" alt="">`;
  } else {
    p.innerHTML = `<div class="text">${esc(o.text)}</div>`;
  }
  const timed = o.kind === 'video' || o.kind === 'audio';
  $('spanbox').hidden = !timed || !S.t.labels.length; $('bar').hidden = !timed; $('clock').hidden = !timed;
  $('valbox').hidden = !Object.keys(S.t.values || {}).length;
  $('textbox').hidden = !S.t.transcribe;
  $('text').value = st.text || '';
  renderValues(); renderLabels(); renderSpans(); renderObjects(); drawBar();
}

function progress() {
  const done = S.t.objects.filter(o => S.rec[o.id].ann).length;
  $('prog').textContent = `object ${S.i + 1} of ${S.t.objects.length} · ${done} of ${S.t.objects.length} labelled`;
  const st = rec();
  $('ostate').innerHTML = st.dirty ? '<span class="warn">not saved</span>' : st.ann ? '<span class="ok">saved</span>' : '<span class="muted">not labelled</span>';
}

function renderLabels() {
  $('labels').innerHTML = S.t.labels.map((l, k) =>
    `<button data-l="${esc(l)}" class="${l === S.label ? 'on' : ''}">${k < 9 ? k + 1 + ' ' : ''}${esc(l)}</button>`).join('');
  for (const b of $('labels').querySelectorAll('button')) b.onclick = () => pick(b.dataset.l);
}

function pick(l) {
  S.label = l;
  if (S.sel >= 0) { rec().spans[S.sel].label = l; touch(); }
  renderLabels(); renderSpans();
}

function problems(st) {
  const out = [], L = st.length, ov = S.t.allow_overlap;
  st.spans.forEach((s, k) => {
    if (!(s.start >= 0 && s.end > s.start)) out[k] = 'start must come before end';
    else if (L && s.end > L + 0.05) out[k] = 'ends after the media';
  });
  if (ov !== true) {
    const order = st.spans.map((s, k) => [s, k]).sort((a, b) => a[0].start - b[0].start);
    for (let a = 0; a < order.length; a++) for (let b = a + 1; b < order.length; b++) {
      const [x, i] = order[a], [y, j] = order[b];
      if (ov === 'across_labels' && x.label !== y.label) continue;
      if (x.end > y.start + 0.05) out[j] = out[j] || `overlaps ${fmt(x.start)} to ${fmt(x.end)}`;
    }
  }
  return out;
}

function renderSpans() {
  const st = rec(), bad = problems(st);
  $('spans').innerHTML = st.spans.length ? st.spans.map((s, k) => `
    <tr class="${k === S.sel ? 'sel' : ''}" data-k="${k}">
      <td><button data-e="start" data-d="-0.1">-</button> ${fmt(s.start)} <button data-e="start" data-d="0.1">+</button></td>
      <td><button data-e="end" data-d="-0.1">-</button> ${fmt(s.end)} <button data-e="end" data-d="0.1">+</button></td>
      <td>${esc(s.label)}${bad[k] ? `<br><span class="warn">${esc(bad[k])}</span>` : ''}</td>
      <td><button data-del="1" title="delete">x</button></td>
    </tr>`).join('') : '<tr><td class="muted">No spans. Saving with none says nothing is here.</td></tr>';
  for (const tr of $('spans').querySelectorAll('tr[data-k]')) {
    const k = +tr.dataset.k;
    tr.onclick = e => {
      const b = e.target.closest('button');
      if (b?.dataset.del) { del(k); return; }
      if (b?.dataset.e) { S.sel = k; nudge(b.dataset.e, +b.dataset.d); return; }
      S.sel = k; const m = media(); if (m) m.currentTime = st.spans[k].start; renderSpans(); drawBar();
    };
  }
  progress();
}

function renderValues() {
  const st = rec();
  $('vals').innerHTML = Object.entries(S.t.values || {}).map(([n, t]) => {
    const v = st.values[n] ?? '';
    const input = Array.isArray(t)
      ? `<select data-v="${esc(n)}"><option value=""></option>${t.map(c => `<option ${String(c) === String(v) ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select>`
      : `<input data-v="${esc(n)}" type="${t === 'number' ? 'number' : 'text'}" step="any" value="${esc(v)}">`;
    return `<label><span>${esc(n)}</span>${input}</label>`;
  }).join('');
  for (const el of $('vals').querySelectorAll('[data-v]')) el.oninput = () => {
    const t = S.t.values[el.dataset.v];
    st.values[el.dataset.v] = el.value === '' ? null : (t === 'number' ? +el.value : el.value);
    touch();
  };
}

function renderObjects() {
  $('objs').innerHTML = S.t.objects.map((o, k) =>
    `<div data-k="${k}" class="${k === S.i ? 'cur' : ''}">${S.rec[o.id].ann ? '✓' : '·'} ${esc(o.id)}</div>`).join('');
  for (const d of $('objs').querySelectorAll('div')) d.onclick = () => go(+d.dataset.k);
  $('objs').querySelector('.cur')?.scrollIntoView({block: 'nearest'});
}

function drawBar() {
  const st = rec(), m = media(), L = st.length || (m && isFinite(m.duration) ? m.duration : 0);
  const pct = x => `${Math.max(0, Math.min(100, 100 * x / (L || 1)))}%`;
  let h = st.spans.map((s, k) => `<div class="sp ${k === S.sel ? 'sel' : ''}" style="left:${pct(s.start)};width:calc(${pct(s.end)} - ${pct(s.start)})" title="${esc(s.label)}"></div>`).join('');
  if (S.pend != null) h += `<div class="pend" style="left:${pct(S.pend)}"></div>`;
  if (m) h += `<div class="head" style="left:${pct(m.currentTime)}"></div>`;
  $('bar').innerHTML = h;
  $('clock').textContent = m ? `${fmt(m.currentTime)} s of ${fmt(L)} s` : '';
  $('pending').textContent = S.pend != null ? `start marked at ${fmt(S.pend)} s, mark the end` : '';
}

function touch() { rec().dirty = true; progress(); drawBar(); }

function markStart() { const m = media(); if (!m) return; S.pend = m.currentTime; drawBar(); }

function markEnd() {
  const m = media(); if (!m || !S.label) return;
  const a = S.pend ?? 0, b = m.currentTime;
  const s = {start: +Math.min(a, b).toFixed(3), end: +Math.max(a, b).toFixed(3), label: S.label};
  if (s.end <= s.start) { $('msg').textContent = 'a span needs an end after its start'; return; }
  rec().spans.push(s); rec().spans.sort((x, y) => x.start - y.start);
  S.sel = rec().spans.indexOf(s); S.pend = null; touch(); renderSpans();
}

function nudge(edge, d) {
  const s = rec().spans[S.sel]; if (!s) return;
  s[edge] = Math.max(0, +(s[edge] + d).toFixed(3));
  const m = media(); if (m) m.currentTime = s[edge];
  touch(); renderSpans();
}

function del(k) { rec().spans.splice(k, 1); S.sel = -1; touch(); renderSpans(); }

async function save() {
  const o = cur(), st = rec();
  st.text = $('text').value;
  const values = Object.fromEntries(Object.entries(st.values).filter(([, v]) => v !== null && v !== '' && !Number.isNaN(v)));
  const payload = {spans: st.spans, values, ...(S.t.transcribe ? {text: st.text} : {}), ...(st.length ? {length: +st.length.toFixed(3)} : {})};
  const metadata = {task: S.t.dataset, kind: 'annotate'};
  try {
    st.ann = st.ann
      ? await call('PATCH', '/v1/annotations/' + encodeURIComponent(st.ann.annotation_id), {payload, metadata})
      : await call('POST', '/v1/annotations', {document_id: o.id, label: 'labelled', actor_id: S.t.by, actor_type: 'user',
          ...(S.t.collection_id ? {collection_id: S.t.collection_id} : {}), metadata, payload});
  } catch (e) { $('msg').textContent = 'save failed: ' + e.message; return false; }
  st.dirty = false;
  const bad = problems(st).filter(Boolean).length;
  $('msg').innerHTML = `<span class="ok">saved ${esc(o.id)}</span>` + (bad ? ` <span class="warn">${bad} span(s) need fixing before export</span>` : '');
  return true;
}

async function go(k) {
  if (k < 0 || k >= S.t.objects.length) return;
  if (rec().dirty && !(await save())) return;
  S.i = k; show();
}

$('save').onclick = async () => { if (await save()) { if (S.i < S.t.objects.length - 1) go(S.i + 1); else show(); } };
$('next').onclick = () => go(S.i + 1);
$('prev').onclick = () => go(S.i - 1);
$('mstart').onclick = markStart;
$('mend').onclick = markEnd;
$('text').oninput = () => { rec().text = $('text').value; touch(); };
$('bar').onclick = e => {
  const m = media(); if (!m || !isFinite(m.duration)) return;
  const r = $('bar').getBoundingClientRect(); m.currentTime = (e.clientX - r.left) / r.width * m.duration; drawBar();
};

document.addEventListener('keydown', e => {
  if (!S.t || e.metaKey || e.ctrlKey || e.altKey || e.target.closest('input, textarea, select')) return;
  const m = media(), k = e.key;
  const act = {
    ' ': () => m && (m.paused ? m.play() : m.pause()),
    'ArrowLeft': () => m && (m.currentTime = Math.max(0, m.currentTime - (e.shiftKey ? 5 : 1))),
    'ArrowRight': () => m && (m.currentTime = m.currentTime + (e.shiftKey ? 5 : 1)),
    '[': markStart, ']': markEnd,
    'Delete': () => S.sel >= 0 && del(S.sel), 'Backspace': () => S.sel >= 0 && del(S.sel),
    'z': () => nudge('start', -0.1), 'x': () => nudge('start', 0.1), 'c': () => nudge('end', -0.1), 'v': () => nudge('end', 0.1),
    'Enter': () => $('save').click(), 'n': () => go(S.i + 1), 'b': () => go(S.i - 1),
  }[k.length === 1 ? k.toLowerCase() : k];
  if (act) { e.preventDefault(); act(); drawBar(); return; }
  if (/^[1-9]$/.test(k) && S.t.labels[+k - 1]) { e.preventDefault(); pick(S.t.labels[+k - 1]); }
});

load();
