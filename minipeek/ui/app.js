// minipeek's UI: no framework, no build. It talks to the same API a Mixpeek client does.
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === 'class' ? (e.className = v) : k.startsWith('on') ? (e[k] = v) : e.setAttribute(k, v);
  for (const k of kids.flat()) e.append(k?.nodeType ? k : document.createTextNode(k ?? ''));
  return e;
};
const COLORS = { bucket: '#0ea5e9', collection: '#22c55e', retriever: '#ef4444', taxonomy: '#f59e0b', cluster: '#f59e0b', candidate: '#a78bfa' };
let NS = localStorage.getItem('minipeek.ns') || '';

async function api(method, path, body, raw = false) {
  const headers = { Authorization: 'Bearer local' };
  if (NS) headers['X-Namespace'] = NS;
  let data;
  if (body !== undefined) {
    if (raw) { headers['Content-Type'] = 'application/x-yaml'; data = body; } else { headers['Content-Type'] = 'application/json'; data = JSON.stringify(body); }
  }
  const r = await fetch(path, { method, headers, body: data });
  const t = await r.text();
  let j; try { j = JSON.parse(t); } catch { j = t; }
  if (!r.ok) throw new Error((j && j.error && j.error.message) || t || r.statusText);
  return j;
}

// ---- namespaces --------------------------------------------------------------------------------------------
async function loadNamespaces(select) {
  const { results } = await api('GET', '/v1/namespaces');
  const s = $('#ns'); s.innerHTML = '';
  for (const n of results) s.append(el('option', { value: n.namespace_name }, n.namespace_name));
  if (select) NS = select;
  if (!results.find((n) => n.namespace_name === NS)) NS = results[0]?.namespace_name || '';
  s.value = NS; localStorage.setItem('minipeek.ns', NS);
}
$('#ns').onchange = async (e) => { NS = e.target.value; localStorage.setItem('minipeek.ns', NS); follow(); if ($('#live').checked) { try { yaml.value = await api('GET', '/v1/manifest/export?seed=false'); gutter(); drawGraph(); } catch {} } route(); };

// ---- designer ----------------------------------------------------------------------------------------------
const yaml = $('#yaml');
function gutter() { $('#gutter').textContent = yaml.value.split('\n').map((_, i) => i + 1).join('\n'); }
yaml.addEventListener('input', (ev) => { if (ev.isTrusted && $('#live').checked) { $('#live').checked = false; $('#feed-meta').textContent = 'live paused: you are editing'; } gutter(); localStorage.setItem('minipeek.yaml', yaml.value); clearTimeout(yaml._t); yaml._t = setTimeout(drawGraph, 250); });
yaml.addEventListener('keydown', (e) => {
  if (e.key === 'Tab') { e.preventDefault(); const s = yaml.selectionStart; yaml.setRangeText('  ', s, yaml.selectionEnd, 'end'); yaml.dispatchEvent(new Event('input')); }
});
yaml.addEventListener('scroll', () => { $('#gutter').scrollTop = yaml.scrollTop; });

let LAST_SPECS = {};
let GHOSTS = {}; // retriever -> [{label, f2, best, collections, stages}]
// Draws into the Designer's graph, or into another svg (the walkthrough's) whose wrapper is followed by an inspector.
async function drawGraph(flash = false, svg = $('#graph'), text = yaml.value) {
  const own = svg.id === 'graph', meta = own ? $('#graph-meta') : {};
  let g;
  try { g = await api('POST', '/ui/graph', { yaml: text }); } catch (e) { meta.textContent = e.message; return; }
  if (g.error) { meta.textContent = g.error; return; }
  const changed = {};
  for (const n of g.nodes) { if (flash && !(n.id in LAST_SPECS)) changed[n.id] = 'flash-new'; else if (flash && LAST_SPECS[n.id] !== n.spec) changed[n.id] = 'flash-changed'; }
  if (own) LAST_SPECS = Object.fromEntries(g.nodes.map((n) => [n.id, n.spec]));
  const gcol = Math.max(0, ...g.nodes.map((n) => n.col)) + 1;
  for (const [ret, list] of Object.entries(GHOSTS)) {
    const keep = [...list.filter((c) => c.best), ...list.filter((c) => !c.best).sort((a, b) => (b.f2 ?? 0) - (a.f2 ?? 0))].slice(0, 6);
    for (const c of keep) {
      const id = `g:${ret}:${c.label}`;
      g.nodes.push({ id, type: 'candidate', label: c.label, col: gcol, sub: `F2 ${c.f2 ?? '…'} · ${c.stages.slice(-2).join(' → ')}`, spec: JSON.stringify(c.body, null, 2), ghost: true, best: c.best });
      for (const col of c.collections || []) g.edges.push({ from: 'c:' + col, to: id, color: '#a78bfa', dash: '4 3', label: '' });
      if (!(c.collections || []).length) g.edges.push({ from: 'r:' + ret, to: id, color: '#a78bfa', dash: '4 3', label: '' });
    }
  }
  meta.textContent = Object.entries(g.counts).filter(([, n]) => n).map(([k, n]) => `${n} ${k}`).join(' · ');
  const colW = 230, rowH = 74, nodeW = 190, nodeH = 50, pad = 28;
  const cols = {};
  for (const n of g.nodes) (cols[n.col] ??= []).push(n);
  const pos = {};
  let maxRows = 0;
  for (const [c, ns] of Object.entries(cols)) {
    ns.forEach((n, i) => { pos[n.id] = { x: pad + c * colW, y: pad + i * rowH }; });
    maxRows = Math.max(maxRows, ns.length);
  }
  const W = pad * 2 + (Math.max(...Object.keys(cols).map(Number), 0) + 1) * colW, H = pad * 2 + maxRows * rowH;
  const fit = Math.max(0.5, Math.min(1, (svg.parentElement.clientWidth - 8) / W));
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', Math.round(W * fit)); svg.setAttribute('height', Math.round(H * fit)); svg.innerHTML = '';
  const NSV = 'http://www.w3.org/2000/svg';
  const mk = (tag, a) => { const e = document.createElementNS(NSV, tag); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); return e; };
  for (const e of g.edges) {
    const a = pos[e.from], b = pos[e.to]; if (!a || !b) continue;
    const x1 = a.x + nodeW, y1 = a.y + nodeH / 2, x2 = b.x, y2 = b.y + nodeH / 2;
    const back = x2 <= x1;
    const d = back ? `M${a.x + nodeW / 2},${a.y + nodeH} C${a.x + nodeW / 2},${y1 + 60} ${b.x + nodeW / 2},${y2 + 60} ${b.x + nodeW / 2},${b.y + nodeH}`
      : `M${x1},${y1} C${x1 + 50},${y1} ${x2 - 50},${y2} ${x2},${y2}`;
    svg.append(mk('path', { d, class: 'edge', stroke: e.color, 'stroke-dasharray': e.dash || '' }));
    if (e.label) { const t = mk('text', { x: (x1 + x2) / 2, y: (y1 + y2) / 2 - 5, 'text-anchor': 'middle', class: 'edge-label' }); t.textContent = e.label; svg.append(t); }
  }
  for (const n of g.nodes) {
    const p = pos[n.id], grp = mk('g', { class: 'node' + (changed[n.id] ? ' ' + changed[n.id] : '') + (n.ghost ? ' ghost' + (n.best ? ' best' : '') : ''), transform: `translate(${p.x},${p.y})` });
    grp.append(mk('rect', { width: nodeW, height: nodeH, stroke: COLORS[n.type] || '#94a3b8' }));
    grp.append(mk('rect', { width: 5, height: nodeH, fill: COLORS[n.type] || '#94a3b8', stroke: 'none', rx: 2 }));
    const t1 = mk('text', { x: 14, y: 21 }); t1.textContent = n.label.length > 24 ? n.label.slice(0, 23) + '…' : n.label;
    const t2 = mk('text', { x: 14, y: 38, class: 'sub' }); t2.textContent = n.sub || n.type;
    grp.append(t1, t2);
    grp.onclick = () => { svg.parentElement.nextElementSibling.textContent = n.type.toUpperCase() + ' ' + n.label + '\n\n' + n.spec; };
    svg.append(grp);
  }
}

function showApply(r, title) {
  const out = $('#apply-out'); out.innerHTML = '';
  out.append(el('div', { class: 'r' }, el('span', { class: 'st ' + (r.success ? 'created' : 'failed') }, r.success ? 'ok' : 'failed'), title));
  for (const x of r.resources) out.append(el('div', { class: 'r' }, el('span', { class: 'st ' + x.status }, x.status), `${x.resource_type} ${x.name}`, x.error ? el('span', { class: 'muted' }, ' ' + x.error) : ''));
  for (const b of r.seed_batches || []) out.append(el('div', { class: 'r' }, el('span', { class: 'st ' + b.status }, b.status), `seed ${b.bucket}: ` + Object.entries(b.documents_written || {}).map(([k, v]) => `${k} ${v}`).join(', '), (b.errors || []).length ? el('span', { class: 'err' }, JSON.stringify(b.errors)) : ''));
  for (const w of r.warnings || []) out.append(el('div', { class: 'r' }, el('span', { class: 'st skipped' }, 'warning'), w));
}
$('#validate').onclick = async () => { try { showApply(await api('POST', '/v1/manifest/apply?dry_run=true', yaml.value, true), 'dry run: nothing written'); } catch (e) { $('#apply-out').innerHTML = `<div class="err">${esc(e.message)}</div>`; } };
$('#apply').onclick = async () => {
  $('#apply').disabled = true; $('#apply').textContent = 'Applying…';
  try {
    const r = await api('POST', '/v1/manifest/apply', yaml.value, true);
    showApply(r, 'applied');
    const nsr = r.resources.find((x) => x.resource_type === 'namespace');
    await loadNamespaces(nsr?.name);
  } catch (e) { $('#apply-out').innerHTML = `<div class="err">${esc(e.message)}</div>`; }
  $('#apply').disabled = false; $('#apply').textContent = 'Apply';
};
$('#load-example').onclick = async () => { yaml.value = await api('GET', '/ui/example'); yaml.dispatchEvent(new Event('input')); };
$('#load-export').onclick = async () => { if (!NS) return; yaml.value = await api('GET', '/v1/manifest/export'); yaml.dispatchEvent(new Event('input')); };

// ---- run a retriever ---------------------------------------------------------------------------------------
let RETRIEVERS = [];
async function loadRun() {
  if (!NS) return;
  RETRIEVERS = (await api('GET', '/v1/retrievers')).results;
  const s = $('#retriever'); s.innerHTML = '';
  for (const r of RETRIEVERS) s.append(el('option', { value: r.retriever_name }, r.retriever_name));
  const want = hashName('run') || localStorage.getItem('minipeek.ret.' + NS);  // #/run/<retriever> opens on it
  if (want && RETRIEVERS.find((r) => r.retriever_name === want)) s.value = want;
  showRetriever();
}
function stageChips(r, stats, p) {
  p.innerHTML = '';
  r.stages.forEach((s, i) => {
    const st = stats?.[s.stage_name || s.stage_id];
    if (i) p.append(el('span', { class: 'arrow' }, '→'));
    p.append(el('div', { class: 'stage' }, el('b', {}, s.stage_name || s.stage_id), el('span', {}, s.stage_id),
      st ? el('span', {}, ' · ', el('span', { class: 'n' }, `${st.input_count}→${st.output_count}`), ` · ${st.duration_ms} ms`) : ''));
  });
}
$('#retriever').onchange = () => { localStorage.setItem('minipeek.ret.' + NS, $('#retriever').value); showRetriever(); };
function showRetriever(stats) {
  const r = RETRIEVERS.find((x) => x.retriever_name === $('#retriever').value);
  const p = $('#pipeline'); p.innerHTML = ''; const f = $('#inputs');
  if (!r) { $('#ret-desc').textContent = 'No retrievers in this namespace yet. Apply a manifest in the Designer.'; f.innerHTML = ''; return; }
  $('#ret-desc').textContent = r.description || '';
  stageChips(r, stats, p);
  if (stats) return;
  f.innerHTML = '';
  const schema = r.input_schema || {};
  const keys = Object.keys(schema).length ? Object.keys(schema) : ['query'];
  for (const k of keys) {
    const spec = schema[k] || { type: 'text' };
    const saved = localStorage.getItem(`minipeek.in.${NS}.${r.retriever_name}.${k}`);
    f.append(el('label', {}, `${k}${spec.required ? ' *' : ''} `, el('span', { class: 'muted' }, spec.type || '')));
    const inp = ['array', 'object'].includes(spec.type) ? el('textarea', { name: k }) : el('input', { name: k, placeholder: spec.description || '' });
    inp.value = saved ?? (spec.default !== undefined ? (typeof spec.default === 'object' ? JSON.stringify(spec.default) : spec.default) : '');
    inp.dataset.type = spec.type || 'text';
    f.append(inp);
  }
  f.onsubmit = (e) => { e.preventDefault(); run(); };
}
function readInputs() {
  const r = $('#retriever').value, out = {};
  for (const inp of $('#inputs').querySelectorAll('input,textarea')) {
    localStorage.setItem(`minipeek.in.${NS}.${r}.${inp.name}`, inp.value);
    if (inp.value === '') continue;
    const t = inp.dataset.type;
    out[inp.name] = ['number', 'integer'].includes(t) ? Number(inp.value) : ['array', 'object', 'boolean'].includes(t) ? JSON.parse(inp.value) : inp.value;
  }
  return out;
}
$('#run-btn').onclick = () => run();
function title(d) {
  for (const k of ['title', 'name', 'label', 'asset_id']) if (typeof d[k] === 'string' && d[k]) return d[k];
  const id = Object.entries(d).find(([k, v]) => k.endsWith('_id') && !['document_id', 'collection_id', 'root_object_id', 'source_object_id', 'source_document_id', 'retriever_id'].includes(k) && typeof v === 'string');
  const text = ['text', 'content', 'description', 'body'].map((k) => d[k]).find((v) => typeof v === 'string');
  return id ? id[1] + (text ? ' · ' + text.slice(0, 48) : '') : text ? text.slice(0, 60) : d.document_id;
}
function media(d) {
  const ref = d.video_segment_url || d.source_video_url;
  const q = (x) => `/ui/media?ns=${encodeURIComponent(NS)}&ref=${encodeURIComponent(x)}`;
  if (ref) {
    const seg = !!d.video_segment_url && d.video_segment_url !== d.source_video_url;
    const t = !seg && d.start_time != null ? `#t=${d.start_time},${d.end_time ?? ''}` : '';
    return el('video', { src: q(ref) + t, muted: '', controls: '', preload: 'metadata', playsinline: '' });
  }
  if (d.image_url) return el('img', { src: q(d.image_url), loading: 'lazy' });
  return null;
}
async function run() {
  const res = $('#results'); res.innerHTML = '<div class="empty">Running…</div>';
  const t0 = performance.now();
  let r;
  try { r = await api('POST', `/v1/retrievers/${encodeURIComponent($('#retriever').value)}/execute`, { inputs: readInputs() }); }
  catch (e) { res.innerHTML = `<div class="err">${esc(e.message)}</div>`; return; }
  $('#run-meta').textContent = `${r.documents.length} results · ${r.stage_statistics.total_duration_ms} ms in the engine · ${Math.round(performance.now() - t0)} ms round trip`;
  showRetriever(r.stage_statistics.stages);
  res.innerHTML = '';
  if ($('#raw').checked) { res.append(el('div', { class: 'raw' }, JSON.stringify(r, null, 2))); return; }
  resultCards(r.documents, res);
}
function resultCards(docs, res) {
  if (!docs.length) { res.append(el('div', { class: 'empty' }, 'No results. Each stage above shows how many documents went in and came out.')); return; }
  const max = Math.max(...docs.map((d) => d.score || 0), 1e-9);
  docs.forEach((d, i) => {
    const fields = Object.entries(d).filter(([k, v]) => !k.startsWith('_') && !['score', 'document_id', 'collection_id', 'video_segment_url', 'source_video_url', 'image_url'].includes(k) && v !== null && typeof v !== 'object').slice(0, 9);
    const nested = Object.entries(d).filter(([k, v]) => !k.startsWith('_') && v && typeof v === 'object').slice(0, 3);
    const ev = d._evidence || [];
    res.append(el('div', { class: 'card' }, media(d) || '',
      el('div', { class: 'body' },
        el('div', { class: 'top' }, el('b', {}, title(d)), el('span', { class: 'rank' }, `#${i + 1}` + (d.score != null ? ` · ${d.score.toFixed(4)}` : ''))),
        d.score != null ? el('div', { class: 'score' }, el('i', { style: `width:${Math.max(2, (100 * d.score) / max)}%` })) : '',
        el('div', { class: 'kv' }, fields.map(([k, v]) => el('div', {}, el('b', {}, k), ' ', String(v).slice(0, 140)))),
        nested.length ? el('div', { class: 'kv' }, nested.map(([k, v]) => el('div', {}, el('b', {}, k), ' ', JSON.stringify(v).slice(0, 180)))) : '',
        ev.length ? el('div', {}, ev.slice(0, 6).map((e) => el('span', { class: 'chip ev' }, `${e.relation}${e.start_time != null ? ` ${(+e.start_time).toFixed(1)}–${(+e.end_time).toFixed(1)}s` : ''}${e.fields && Object.values(e.fields).some(Boolean) ? ' ' + Object.values(e.fields).join(' ') : ''}`))) : '',
        el('div', {}, el('span', { class: 'chip' }, d.document_id), d.root_object_id ? el('span', { class: 'chip' }, 'root ' + d.root_object_id) : ''))));
  });
}

// ---- browse ------------------------------------------------------------------------------------------------
async function loadBrowse() {
  if (!NS) return;
  const { results } = await api('GET', '/v1/collections');
  const ul = $('#collections'); ul.innerHTML = '';
  for (const c of results) {
    const li = el('li', {}, el('span', {}, c.collection_name), el('span', { class: 'muted' }, String(c.document_count)));
    li.onclick = () => { [...ul.children].forEach((x) => x.classList.remove('on')); li.classList.add('on'); showDocs(c.collection_name); };
    ul.append(li);
  }
  const want = hashName('browse');  // #/browse/<collection> opens on it
  const first = [...ul.children].find((li) => li.firstChild.textContent === want) || ul.firstChild;
  if (first) first.click();
}
let CURRENT = null;
$('#doc-filter').addEventListener('keydown', (e) => { if (e.key === 'Enter' && CURRENT) showDocs(CURRENT); });
async function showDocs(name) {
  CURRENT = name; $('#coll-title').textContent = name;
  const body = { limit: 200 };
  const f = $('#doc-filter').value.trim();
  if (f) {
    if (f.startsWith('{')) body.filters = JSON.parse(f);
    else { const m = f.match(/^([\w.]+)\s*(=|!=|>=|<=|>|<)\s*(.+)$/); if (m) { const op = { '=': 'eq', '!=': 'ne', '>': 'gt', '>=': 'gte', '<': 'lt', '<=': 'lte' }[m[2]]; let v = m[3].trim(); if (!isNaN(+v)) v = +v; body.filters = { AND: [{ field: m[1], operator: op, value: v }] }; } }
  }
  await docsTable(name, body.filters, $('#docs'));
}
// A collection's documents as a table in `box`. With `keep`, only the first few documents it accepts.
async function docsTable(name, filters, box, keep) {
  const body = { limit: 200 };
  if (filters) body.filters = filters;
  try {
    const r = await api('POST', `/v1/collections/${encodeURIComponent(name)}/documents/list`, body);
    const rows = keep ? r.results.filter(keep).slice(0, 5) : r.results;
    const cols = [...new Set(rows.flatMap((d) => Object.keys(d)))].filter((k) => k !== '_internal');
    const t = el('table', {}, el('tr', {}, cols.map((c) => el('th', {}, c))));
    for (const d of rows) t.append(el('tr', {}, cols.map((c) => el('td', { title: JSON.stringify(d[c] ?? '') }, typeof d[c] === 'object' && d[c] !== null ? JSON.stringify(d[c]) : String(d[c] ?? '')))));
    box.innerHTML = ''; box.append(el('div', { class: 'pad muted' }, keep ? `${rows.length} documents of ${name}` : `${r.pagination.total} documents`), t);
  } catch (e) { box.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}

// ---- walkthrough: a namespace's story in a few steps, from the file named by MINIPEEK_WALKTHROUGH --------------
const walkSteps = () => api('GET', '/ui/walkthrough/steps');
async function loadWalk(n) {
  const w = await walkSteps(), steps = w.steps || [];
  if (w.namespace && NS !== w.namespace) { await loadNamespaces(w.namespace); follow(); }
  const i = Math.min(Math.max(n || 1, 1), steps.length || 1) - 1, s = steps[i];
  const go = (j) => { location.hash = '#/walkthrough/' + (j + 1); };
  $('#walk-title').textContent = w.title || 'Walkthrough';
  const ol = $('#walk-steps'); ol.innerHTML = '';
  steps.forEach((x, j) => {
    const li = el('li', { class: j === i ? 'on' : '' }, el('span', {}, `${j + 1}. ${x.title || x.view}`), x.errors.length ? el('span', { class: 'err' }, '!') : '');
    li.onclick = () => go(j); ol.append(li);
  });
  $('#walk-step-title').textContent = s ? `${i + 1} of ${steps.length} · ${s.title || s.view}` : '';
  $('#walk-says').textContent = s?.says || '';
  $('#walk-prev').disabled = i < 1; $('#walk-prev').onclick = () => go(i - 1);
  $('#walk-next').disabled = i >= steps.length - 1; $('#walk-next').onclick = () => go(i + 1);
  // each visit draws into a box of its own, so a slow step that finishes late cannot write into the next one
  const box = el('div', { class: 'walk-box' }); $('#walk-body').innerHTML = ''; $('#walk-body').append(box);
  const errors = w.error ? [w.error] : s ? s.errors : ['This walkthrough has no steps.'];
  if (errors.length) { box.append(errors.map((e) => el('div', { class: 'err' }, e))); return; }
  try {
    if (s.view === 'browse') await docsTable(s.collection, s.filter?.field ? { AND: [{ field: s.filter.field, operator: s.filter.operator || 'eq', value: s.filter.value }] } : s.filter, box);
    if (s.view === 'run') await walkRun(s, box);
    if (s.view === 'taxonomy') await walkTaxonomy(s.taxonomy, box);
    if (s.view === 'graph') {
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      box.append(el('div', { class: 'walk-graph' }, svg), el('div', { class: 'inspector' }));
      await drawGraph(false, svg, await api('GET', '/v1/manifest/export?seed=false'));
    }
  } catch (e) { box.append(el('div', { class: 'err' }, e.message)); }
}
// The step's retriever with its stage counts and results; `also_run` beside it, on the same inputs.
async function walkRun(s, box) {
  RETRIEVERS = (await api('GET', '/v1/retrievers')).results;
  const cols = el('div', { class: 'walk-cols' });
  box.append(el('div', { class: 'pad kv' }, Object.entries(s.inputs || {}).map(([k, v]) => el('div', {}, el('b', {}, k), ' ', typeof v === 'object' ? JSON.stringify(v) : String(v)))), cols);
  await Promise.all([s.retriever, s.also_run].filter(Boolean).map(async (name) => {
    const r = RETRIEVERS.find((x) => x.retriever_name === name);
    const pipe = el('div', { class: 'pipeline' }), meta = el('span', { class: 'muted' }), res = el('div', { class: 'cards' }, el('div', { class: 'empty' }, 'Running…'));
    cols.append(el('div', { class: 'walk-col' }, el('div', { class: 'bar small' }, el('a', { class: 'title', href: '#/run/' + encodeURIComponent(name) }, name), el('span', { class: 'grow' }), meta),
      el('p', { class: 'muted pad' }, r.description || ''), pipe, res));
    stageChips(r, null, pipe);
    try {
      const out = await api('POST', `/v1/retrievers/${encodeURIComponent(name)}/execute`, { inputs: s.inputs || {} });
      meta.textContent = `${out.documents.length} results · ${out.stage_statistics.total_duration_ms} ms in the engine`;
      stageChips(r, out.stage_statistics.stages, pipe);
      res.innerHTML = ''; resultCards(out.documents, res);
    } catch (e) { res.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
  }));
}
// A taxonomy from the API's own records: its list, its lookup retriever, where it is applied and what it writes.
async function walkTaxonomy(name, box) {
  const t = await api('GET', '/v1/taxonomies/' + encodeURIComponent(name));
  const cols = (await api('GET', '/v1/collections')).results, rets = (await api('GET', '/v1/retrievers')).results;
  const cfg = t.config || {}, sc = cfg.source_collection || {};
  const src = cols.find((c) => c.collection_id === sc.collection_id), lookup = rets.find((r) => r.retriever_id === cfg.retriever_id);
  const fields = (sc.enrichment_fields || []).map((f) => (typeof f === 'string' ? f : f.target_field || f.field_path));
  const applied = cols.filter((c) => (c.taxonomy_applications || []).some((a) => a.taxonomy_id === t.taxonomy_id)).map((c) => c.collection_name);
  const row = (k, v) => el('div', {}, el('b', {}, k), ' ', v || 'none');
  box.append(el('div', { class: 'pad kv' }, row('taxonomy', t.taxonomy_name), row('labels come from', src?.collection_name),
    row('lookup retriever', lookup?.retriever_name), row('applied to', applied.join(', ')), row('writes', fields.join(', '))));
  const list = el('div', {}), docs = el('div', {});
  box.append(el('div', { class: 'bar small' }, el('span', { class: 'title' }, 'The list')), list);
  if (src) await docsTable(src.collection_name, null, list);
  else list.append(el('div', { class: 'kv pad' }, (t.nodes || []).map((x) => el('div', {}, el('b', {}, x.label), ' ', x.description || ''))));
  if (!applied.length || !fields.length) return;
  box.append(el('div', { class: 'bar small' }, el('span', { class: 'title' }, `Documents of ${applied[0]} with ${fields[0]}`)), docs);
  await docsTable(applied[0], null, docs, (d) => d[fields[0]] != null);
}


// ---- experiments: explore() runs, shown live -----------------------------------------------------------------
let EXP = null, EXP_TIMER = null;
const esc = (x) => String(x ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const f3 = (x) => (x == null ? '–' : Number(x).toFixed(3));
async function loadExperiments(id) {
  const { results } = await api('GET', '/ui/experiments');
  if (!location.hash.startsWith('#/explore')) return;
  const ul = $('#exp-list'); ul.innerHTML = '';
  const pick = id || EXP || results[0]?.id;
  for (const r of results) {
    const trial = r.kind === 'extractor';
    const countLabel = noun => r.variants + ' ' + noun + (r.variants === 1 ? '' : 's');
    const label = r.metric === 'progress' ? countLabel('task') + (r.status === 'running' ? ' · running' : '')
      : trial ? `${r.status} · ${countLabel('iteration')}${r.score == null ? '' : ' · ' + r.metric.toUpperCase() + ' ' + f3(r.score)}` : null;
    const li = el('li', { class: r.id === pick ? 'on' : '', tabindex: '0', role: 'link' },
      trial ? el('small', {}, 'EXTRACTOR · ' + new Date(r.created_at).toLocaleDateString()) : '',
      el('div', {}, r.goal || r.id),
      el('div', { class: 'muted' }, label || `${r.status === 'running' ? '● running' : r.status} · ${r.variants} tried · best F2 ${f3(r.f2)}`));
    li.onclick = () => { location.hash = '#/explore/' + r.id; };
    li.onkeydown = e => { if (e.key === 'Enter') li.click(); };
    ul.append(li);
  }
  if (pick) await showExperiment(pick); else $('#exp').innerHTML = '<div class="pad muted">No experiment yet. Ask your agent to explore your samples with minipeek.</div>';
}
function roundChart(r) {
  const vs = (r.variants || []).filter((v) => v.score);
  if (!vs.length) return '';
  const W = 520, H = 150, P = 28, maxR = Math.max(1, ...vs.map((v) => v.round || 0));
  const ys = vs.map((v) => v.score.f2), lo = Math.max(0, Math.min(...ys) - 0.05), hi = Math.min(1, Math.max(...ys) + 0.05);
  const x = (i) => P + (W - 2 * P) * (i / maxR), y = (f) => H - P - (H - 2 * P) * ((f - lo) / (hi - lo || 1));
  const dots = vs.map((v) => `<circle cx="${x(v.round || 0)}" cy="${y(v.score.f2)}" r="${v.id === r.winner ? 6 : 4}" class="${v.id === r.winner ? 'win' : 'try'}"><title>${esc(v.id)}: F2 ${f3(v.score.f2)}</title></circle>`).join('');
  const best = (r.rounds || []).filter((x2) => x2.f2 != null && (x2.kept !== false));
  const line = best.map((b, i) => `${i ? 'L' : 'M'}${x(b.round)},${y(b.f2)}`).join(' ');
  const ticks = Array.from({ length: maxR + 1 }, (_, i) => `<text x="${x(i)}" y="${H - 8}" class="ax">r${i}</text>`).join('');
  return `<svg class="chart" viewBox="0 0 ${W} ${H}"><text x="4" y="14" class="ax">F2 by round (each dot a decomposition; the line is the best kept)</text>
    <text x="4" y="${y(hi) + 4}" class="ax">${hi.toFixed(2)}</text><text x="4" y="${y(lo) + 4}" class="ax">${lo.toFixed(2)}</text>
    <path d="${line}" class="best"/>${dots}${ticks}</svg>`;
}
async function showExperiment(id) {
  EXP = id;
  let r; try { r = await api('GET', '/ui/experiments/' + encodeURIComponent(id)); } catch (e) { $('#exp').innerHTML = `<div class="err">${esc(e.message)}</div>`; return; }
  if (EXP !== id || !location.hash.startsWith('#/explore')) return;
  clearTimeout(EXP_TIMER);
  const run = r.status === 'running';
  if (r.kind === 'extractor') {
    if (r.metric === 'progress') showExtractorProgress(r); else showExtractorTrial(r);
    if (run) EXP_TIMER = setTimeout(() => loadExperiments(id), r.metric === 'progress' ? 5000 : 1200);
    return;
  }
  const samples = Object.entries(r.samples || {}).map(([k, v]) => `${v} ${k}`).join(', ');
  const rows = (r.variants || []).map((v) => {
    const s = v.score || {};
    return `<tr class="${v.id === r.winner ? 'winner' : ''} ${v.error ? 'bad' : ''}"><td>r${v.round ?? 0}</td>
      <td><b>${esc(v.id)}</b>${v.id === r.winner ? ' <span class="chip win">winner</span>' : ''}<div class="muted">${esc(v.why || '')}</div>${v.tree_text ? `<div class="muted tree">${esc(v.tree_text)}</div>` : ''}</td>
      ${v.error ? `<td colspan="9" class="err">${esc(v.error)}</td>` : `<td>${f3(s.f2)}</td><td>${f3(s.f1)}</td><td>${f3(s.precision)}</td><td>${f3(s.recall)}</td><td>${f3(s.ndcg10)}</td>
      <td title="${esc(Object.entries((v.profile || {}).phases_s || {}).map(([k, x]) => k + ' ' + x + ' s').join(', '))}">${v.profile ? v.profile.wall_s.toFixed(2) + ' s' : (v.apply_s ?? '–') + ' s'}${v.built && v.built.length ? '<div class="muted">built ' + esc(v.built.join(', ')) + '</div>' : (v.profile ? '<div class="muted">reused layers</div>' : '')}</td><td>${v.query_ms ?? '–'} ms</td><td>${Object.values(v.documents || {}).reduce((a, b) => a + b, 0)}</td><td>${v.store_bytes != null ? (v.store_bytes / 1024).toFixed(0) + ' KB' : '–'}</td>`}</tr>`;
  }).join('');
  const qs = (r.winner_queries || []).map((q) => {
    const hit = q.expect.length ? q.expect.some((e) => q.got.includes(e)) : !q.got.length;
    return `<tr class="${hit ? '' : 'miss'}"><td>${hit ? '✓' : '✗'}</td><td>${esc(q.query)}${q.heldout ? ' <span class="chip">held out</span>' : ''}</td>
      <td>${q.expect.map(esc).join(', ') || '<span class="muted">nothing</span>'}</td>
      <td>${q.got.map((g) => (q.expect.includes(g) ? `<b class="ok">${esc(g)}</b>` : esc(g))).join(', ')}</td></tr>`;
  }).join('');
  const h = r.heldout;
  $('#exp').innerHTML = `<div class="pad exp">
    <h2>${esc(r.goal)}</h2>
    <div class="chips"><span class="chip">${esc(samples)}</span><span class="chip">${r.queries} ${r.self_check ? 'self-check queries' : 'example queries'}</span>
      <span class="chip ${run ? 'run' : ''}">${run ? '● running, round ' + ((r.rounds || []).length) : esc(r.status)}</span>
      ${r.seconds ? `<span class="chip">${r.seconds} s</span>` : ''}${r.peak_rss_mb ? `<span class="chip">peak ${Math.round(r.peak_rss_mb)} MB</span>` : ''}
      ${r.embedder ? `<span class="chip">${esc([].concat(r.embedder).join(', '))}</span>` : ''}</div>
    ${r.self_check ? '<p class="note">No examples were given, so each sample was searched for with its own words. That ranks decompositions but flatters them: give a few real searches and the files they should find for a true measure.</p>' : ''}
    ${(r.warnings || []).length ? `<p class="note">${r.warnings.map(esc).join('<br>')}</p>` : ''}
    ${r.winner ? `<div class="verdict"><div><div class="muted">Best decomposition</div><div class="big">${esc(r.winner)}</div>
        <div class="muted">${esc((r.variants.find((v) => v.id === r.winner) || {}).why || '')}</div>
        ${r.tree_text ? `<div class="muted">Tree, ${r.depth} tier${r.depth === 1 ? '' : 's'} deep: ${esc(r.tree_text)} (Open in Designer draws it)</div>` : ''}</div>
      <div><div class="muted">F2 / F1 / NDCG@10${r.retriever === 'search_tuned' ? ', after tuning' : ''}</div><div class="big">${f3(r.winner_score?.f2)} / ${f3(r.winner_score?.f1)} / ${f3(r.winner_score?.ndcg10)}</div>
        <div class="muted">${h ? `held-out F2 ${f3(h.winner_f2)} vs baseline ${f3(h.baseline_f2)}: ${h.passed ? 'pass' : 'worse'}` : 'too few examples to hold some out (need 9)'}</div></div>
      <div class="actions"><button class="primary" id="exp-open">Open in Designer</button><button id="exp-run">Search it</button></div></div>` : ''}
    ${r.profile ? `<div class="chips">${['first result ' + (r.time_to_first_result_s ?? '–') + ' s', 'total ' + r.seconds + ' s', 'peak ' + Math.round(r.profile.peak_rss_mb) + ' MB', r.profile.cpu_s + ' CPU-s',
      ...Object.entries(r.profile.phases_s || {}).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([k, x]) => k + ' ' + x.toFixed(1) + ' s'),
      ...Object.entries(r.profile.counts || {}).filter(([k]) => /computed|pairs|llm_calls|llm_usd/.test(k)).map(([k, x]) => k.replace(/_/g, ' ') + ' ' + (k === 'llm_usd' ? '$' + x.toFixed(4) : Math.round(x)))]
      .map((t) => `<span class="chip">${esc(t)}</span>`).join('')}</div>` : ''}
    ${roundChart(r)}
    ${r.stopped ? `<p class="muted">Stopped: ${esc(r.stopped)}${r.tune ? ` · tune: ${esc(r.tune.picked)} ${r.tune.accepted ? '(saved as search_tuned)' : '(kept)'}` : ''}</p>` : ''}
    <h3>Every decomposition tried</h3>
    <div class="table-wrap"><table class="exp-table"><thead><tr><th>round</th><th>decomposition</th><th>F2</th><th>F1</th><th>precision</th><th>recall</th><th>NDCG@10</th><th>round time</th><th>query</th><th>docs</th><th>on disk</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${qs ? `<h3>The winner, query by query</h3><div class="table-wrap"><table class="exp-table"><thead><tr><th></th><th>search</th><th>should find</th><th>found (top ${r.k})</th></tr></thead><tbody>${qs}</tbody></table></div>` : ''}
    ${r.namespace ? `<h3>Next</h3><pre class="cmd">minipeek search ${esc(r.namespace)} ${esc(r.retriever)} "..."
minipeek export ${esc(r.namespace)} --mvs ./share        # .mvs + manifest
minipeek push ${esc(r.namespace)} --api https://api.mixpeek.com   # scale it with Mixpeek</pre>` : ''}
  </div>`;
  if (r.namespace) {
    $('#exp-open').onclick = async () => { await loadNamespaces(r.namespace); location.hash = '#/designer'; yaml.value = await api('GET', '/v1/manifest/export?seed=false'); gutter(); drawGraph(); };
    $('#exp-run').onclick = async () => { await loadNamespaces(r.namespace); location.hash = '#/run'; };
  }
  clearTimeout(EXP_TIMER);
  if (run && location.hash.startsWith('#/explore')) EXP_TIMER = setTimeout(() => loadExperiments(EXP), 1000);
}

// ---- extractors: every trial of one, from the trial log ---------------------------------------------------------
let BOARD = null, BY = null, SHOWN = null;
const signed = (x) => (x > 0 ? '+' : '') + f3(x);
async function loadTrials(name) {
  const { results } = await api('GET', '/ui/trials');
  const pick = name || BOARD || results[0]?.dataset;
  const ul = $('#trial-list'); ul.innerHTML = '';
  for (const r of results) {
    const li = el('li', { class: r.dataset === pick ? 'on' : '' }, el('div', {}, r.dataset),
      el('div', { class: 'muted' }, `${r.trials} trial${r.trials === 1 ? '' : 's'} · ${r.best ? `${r.best} ${f3(r.score)}` : 'none complete'}${r.truth === 'model' ? ' · stand-in truth' : ''}`));
    li.onclick = () => { location.hash = '#/trials/' + encodeURIComponent(r.dataset); };
    ul.append(li);
  }
  if (!pick) { $('#board').innerHTML = '<div class="pad muted">No trial yet. Write an answer key, freeze it, then <code>minipeek measure KEY PREDICTIONS --note "what you tried"</code>.</div>'; return; }
  if (pick !== BOARD) { BY = null; SHOWN = null; }
  BOARD = pick;
  await showBoard();
}
function trialChart(t) {
  const rs = t.trials.filter((r) => r.score != null);
  if (rs.length < 2) return '';
  const W = 520, H = 150, P = 28, ys = rs.map((r) => r.score);
  const lo = Math.max(0, Math.min(...ys) - 0.05), hi = Math.min(1, Math.max(...ys) + 0.05);
  const x = (i) => P + (W - 2 * P) * (i / (rs.length - 1)), y = (v) => H - P - (H - 2 * P) * ((v - lo) / (hi - lo || 1));
  let top = -1;
  const line = rs.map((r, i) => { top = Math.max(top, r.score); return `${i ? 'L' : 'M'}${x(i)},${y(top)}`; }).join(' ');
  const every = Math.ceil(rs.length / 16);
  return `<svg class="chart" viewBox="0 0 ${W} ${H}"><text x="4" y="14" class="ax">${esc(t.by)} by trial (each dot a trial; the line is the highest so far)</text>
    <text x="4" y="${y(hi) + 4}" class="ax">${hi.toFixed(2)}</text><text x="4" y="${y(lo) + 4}" class="ax">${lo.toFixed(2)}</text><path d="${line}" class="best"/>
    ${rs.map((r, i) => `<circle cx="${x(i)}" cy="${y(r.score)}" r="${r.n === t.best ? 6 : 4}" class="${r.n === t.best ? 'win' : 'try'}"><title>${r.n} ${esc(r.name)}: ${f3(r.score)}</title></circle>${i % every ? '' : `<text x="${x(i)}" y="${H - 8}" class="ax">${r.n}</text>`}`).join('')}</svg>`;
}
const usd = (x) => (x == null ? 'not measured' : x === 0 ? '$0' : '$' + (x < 0.01 ? x.toPrecision(2) : x.toFixed(3)));
const secs = (x) => (x == null ? 'not measured' : x.toFixed(2) + ' s');
function trialTable(t) {
  const of = (n) => t.trials.find((r) => r.n === n);
  const card = (what, r, big, small) => `<div><div class="muted">${what}</div><div class="big">${r ? esc(r.name) : '–'}</div><div class="muted">${r ? big : small}</div></div>`;
  const best = of(t.best), cheap = of(t.cheapest), fast = of(t.fastest);
  const searched = t.trials.some((r) => r.search), revised = t.trials.some((r) => r.revision != null);
  const rows = [...t.trials].reverse().map((r) => {
    const marks = ['best', 'cheapest', 'fastest'].filter((w) => t[w] === r.n).map((w) => ` <span class="chip win">${w}</span>`).join('');
    const vs = Object.entries(r.baselines).map(([b, v]) => `${esc(b)} ${f3(v.score)}`).join('<br>');
    const tags = Object.entries(r.tags).map(([k, v]) => `${k}: ${v}`).concat(r.next ? ['next: ' + r.next] : []).map(esc).join(' · ');
    return `<tr class="pickable ${r.n === t.best ? 'winner' : ''} ${r.n === SHOWN ? 'shown' : ''}" data-n="${r.n}" tabindex="0"><td>${r.n}</td>
      <td><b>${esc(r.name)}</b>${marks}${r.refused ? ` <span class="chip">${r.refused} refused</span>` : ''}${r.missing ? ` <span class="chip">${r.missing} missing</span>` : ''}<div>${esc(r.note || '')}</div><div class="muted">${tags}</div></td>
      <td><b>${f3(r.score)}</b>${r.ties_best && r.n !== t.best ? '<div class="muted">ties the best</div>' : ''}</td><td>${vs || '–'}${vs ? `<div class="muted">${r.refused ? 'not judged: something was refused' : (r.wins ? 'beats all' : 'does not beat all') + ' on ' + esc(r.decided_on)}</div>` : ''}</td>
      <td>${usd(r.cost_usd)}</td><td>${secs(r.seconds)}</td>${!searched ? '' : `<td>${r.search ? `${f3(r.search.ndcg10)}<div class="muted">${esc(r.search.retriever)}: ${esc((r.search.stages || []).join(' → '))}</div>` : '–'}</td>`}${revised ? `<td>${r.revision ?? '–'}</td>` : ''}</tr>`;
  }).join('');
  return `<div class="chips"><span class="chip">${esc(t.split === 'heldout' ? 'held-out objects' : t.split + ' objects')}</span>
      <span class="chip ${t.truth === 'model' ? 'warn' : ''}">scored against ${esc(t.basis)}</span>${t.setting ? `<span class="chip">${esc(t.setting === 'chained' ? 'chained: from the raw file' : 'isolated: given correct inputs')}</span>` : ''}
      <span class="chip">key version ${esc(t.version)}</span>${t.split === 'heldout' && t.trials.length > 1 ? `<span class="chip">held-out scored ${t.trials.length} times</span>` : ''}</div>
    <div class="verdict three">${card('Best', best, best && `${esc(t.by)} ${f3(best.score)}`, 'every trial had something refused')}
      ${card('Cheapest that ties with it', cheap, cheap && usd(cheap.cost_usd) + ' an object', 'no cost measured')}
      ${card('Fastest that ties with it', fast, fast && secs(fast.seconds) + ' an object', 'no time measured')}</div>
    ${trialChart(t)}
    <div class="table-wrap"><table class="exp-table"><thead><tr><th>trial</th><th>what was tried</th><th>${esc(t.by)}</th><th>baselines</th><th>cost an object</th><th>time an object</th>${searched ? '<th>search NDCG@10</th>' : ''}${revised ? '<th>revision</th>' : ''}</tr></thead><tbody>${rows}</tbody></table></div>`;
}
async function showBoard() {
  let b; try { b = await api('GET', `/ui/trials/board?dataset=${encodeURIComponent(BOARD)}${BY ? '&by=' + encodeURIComponent(BY) : ''}`); } catch (e) { $('#board').innerHTML = `<div class="err">${esc(e.message)}</div>`; return; }
  $('#board').innerHTML = `<div class="pad exp"><h2>${esc(b.dataset)}</h2>
    <label class="muted">Rank on <select id="board-by">${b.rank_on.map((m) => `<option ${m === b.by ? 'selected' : ''}>${esc(m)}</option>`).join('')}</select></label>
    ${b.tables.map(trialTable).join('<hr>')}<div id="trial-objects"></div></div>`;
  $('#board-by').onchange = (e) => { BY = e.target.value; showBoard(); };
  for (const tr of document.querySelectorAll('#board tr.pickable')) {
    tr.onclick = () => showTrial(+tr.dataset.n, b.by);
    tr.onkeydown = (e) => { if (e.key === 'Enter') tr.onclick(); };
  }
  if (SHOWN) await showTrial(SHOWN, b.by, false);
}
async function showTrial(n, by, move = true) {
  SHOWN = n;
  document.querySelectorAll('#board tr.pickable').forEach((x) => x.classList.toggle('shown', +x.dataset.n === n));
  const box = $('#trial-objects');
  let rows; try { rows = (await api('GET', `/ui/trials/objects?dataset=${encodeURIComponent(BOARD)}&n=${n}&by=${encodeURIComponent(by)}`)).results; } catch (e) { box.innerHTML = `<p class="muted">${esc(e.message)}</p>`; return; }
  const names = Object.keys(rows[0]?.baselines || {});
  box.innerHTML = `<h3>Trial ${n}, one by one on ${esc(by)}, worst first</h3><div class="table-wrap"><table class="exp-table"><thead><tr><th>${by.startsWith('search_') ? 'search' : 'object'}</th><th>score</th>${names.map((b) => `<th>${esc(b)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map((r) => `<tr class="${r.score < 1 ? 'miss' : ''}"><td>${esc(r.object)}${r.why ? `<div class="err">${esc(r.why)}</div>` : ''}</td><td>${f3(r.score)}</td>${names.map((b) => `<td>${f3(r.baselines[b])} <span class="muted">${r.baselines[b] == null ? '' : signed(r.score - r.baselines[b])}</span></td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  if (move) box.scrollIntoView({ behavior: 'smooth' });
}

// ---- live: follow the namespace as anything changes it ---------------------------------------------------------
let ES = null, REFRESH = null;
function feedLine(e) {
  const t = new Date(e.ts * 1000).toLocaleTimeString();
  const s = {
    resource: () => `${e.action} ${e.type} ${e.name}${e.extractor ? ' (' + e.extractor + ')' : ''}`,
    apply: () => `manifest applied: ${e.created} created, ${e.updated} updated, ${e.failed} failed`,
    batch: () => `batch ${e.status} in ${e.seconds}s: ` + Object.entries(e.documents_written || {}).map(([k, v]) => `${k} ${v}`).join(', '),
    execute: () => `${e.retriever}(${JSON.stringify(e.inputs).slice(0, 60)}) → ${e.results} in ${e.ms} ms`,
    eval: () => `eval ${e.retriever} [${e.split}]: F2 ${e.f2} NDCG@10 ${e.ndcg10} (n=${e.n})`,
    candidate: () => `${e.retriever} r${e.round} ${e.candidate}: F2 ${e.f2}${e.f2_se != null ? ' ± ' + e.f2_se : ''}${e.best ? '  ← best so far' : ''}`,
    explore: () => e.phase === 'variant' ? `explore ${e.namespace}: r${e.round} ${e.variant} F2 ${e.f2 ?? 'failed'}${e.best ? '  ← best so far' : ''}` : `explore ${e.namespace}: ${e.phase}${e.winner ? ' → ' + e.winner + ' (F2 ' + e.f2 + ')' : ''}`,
    measure: () => `trial ${e.trial} of ${e.dataset}: ${e.candidate} ${e.measure} ${f3(e.score)} (${e.split}, n=${e.n})${e.best ? '  ← beats every baseline' : ''}`,
    decision: () => e.experiment ? `${e.retriever} · ${e.picked} (${e.accepted ? 'accepted' : 'kept baseline'})` : `${e.retriever}: picked ${e.picked} (held-out F2 ${e.heldout_picked} vs ${e.heldout_baseline}) ${e.accepted ? 'accepted' : 'kept baseline'}`,
  }[e.kind];
  const li = el('li', { class: 'k-' + e.kind + (e.best ? ' best' : '') }, el('span', { class: 't' }, t), el('span', { class: 'k' }, e.kind), s ? s() : JSON.stringify(e));
  const f = $('#feed'); f.prepend(li); while (f.children.length > 300) f.lastChild.remove();
}
function onEvent(e) {
  feedLine(e);
  if (e.kind === 'measure' && location.hash.startsWith('#/trials')) { clearTimeout(EXP_TIMER); EXP_TIMER = setTimeout(() => loadTrials(), 200); }
  if (e.kind === 'candidate') {
    if (e.round === 0) GHOSTS[e.retriever] = [];
    const list = (GHOSTS[e.retriever] ??= []);
    if (e.best) list.forEach((c) => (c.best = false));
    list.push({ label: e.candidate, f2: e.f2, best: e.best, stages: e.stages || [], collections: e.collections || [], body: e.body });
  }
  if (e.kind === 'decision' && GHOSTS[e.retriever]) {
    for (const c of GHOSTS[e.retriever]) { c.best = c.label === e.picked; if (c.best) c.label += e.accepted ? ' ✓ saved' : ' (kept baseline)'; }
  }
  if (!$('#live').checked) return;
  clearTimeout(REFRESH);
  REFRESH = setTimeout(async () => {
    if (!NS && e.namespace) await loadNamespaces(e.namespace);
    if (['resource', 'apply', 'batch', 'decision'].includes(e.kind) && NS) {
      try { const m = await api('GET', '/v1/manifest/export?seed=false'); if (m !== yaml.value) { yaml.value = m; gutter(); } } catch {}
      if (e.kind === 'resource' && e.type === 'namespace') { await loadNamespaces(NS || e.name); }
    }
    drawGraph(true);
  }, 250);
}
function follow() {
  if (ES) ES.close();
  $('#feed').innerHTML = ''; GHOSTS = {};
  ES = new EventSource('/ui/events' + (NS ? '?ns=' + encodeURIComponent(NS) : ''));
  ES.onmessage = (m) => onEvent(JSON.parse(m.data));
  ES.onopen = () => { $('#feed-meta').textContent = 'live'; };
  ES.onerror = () => { $('#feed-meta').textContent = 'reconnecting…'; };
}
$('#live').onchange = async () => { if ($('#live').checked && NS) { yaml.value = await api('GET', '/v1/manifest/export?seed=false'); gutter(); drawGraph(); } };

// ---- theme ---------------------------------------------------------------------------------------------------
$('#theme').onclick = () => {
  const cur = document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  const next = cur === 'light' ? 'dark' : 'light';
  document.documentElement.dataset.theme = next; localStorage.setItem('minipeek.theme', next);
};

// ---- routing -----------------------------------------------------------------------------------------------
// ---- upload: Mixpeek's create, PUT, confirm (uploads.py), one file at a time, processed on confirm ---------
const MEDIA_TYPES = ['video', 'image', 'audio', 'text'];
async function loadUpload() {
  const sel = $('#up-bucket'); const keep = sel.value; sel.innerHTML = '';
  if (!NS) { $('#up-hint').textContent = 'Apply a manifest first (Designer), or open /ui/?manifest=<link or path>.'; return; }
  const { results } = await api('GET', '/v1/buckets');
  for (const b of results) {
    const props = Object.entries((b.bucket_schema || {}).properties || {}).filter(([, p]) => MEDIA_TYPES.includes(p.type));
    if (props.length) sel.append(el('option', { value: b.bucket_name, 'data-types': props.map(([n, p]) => `${n} (${p.type})`).join(', ') }, b.bucket_name));
  }
  if (keep) sel.value = keep;
  const hint = () => { const o = sel.selectedOptions[0]; $('#up-hint').textContent = o ? `goes into ${o.value}: ${o.dataset.types}` : 'No bucket here takes files.'; };
  sel.onchange = hint; hint();
}
async function uploadFiles(files) {
  const bucket = $('#up-bucket').value; if (!bucket) return;
  $('#up-done').hidden = true; let ok = 0, docs = 0;
  for (const f of files) {
    const st = el('span', { class: 'muted' }, 'uploading…');
    $('#up-list').append(el('li', {}, el('span', { class: 'grow' }, f.name), el('span', { class: 'muted' }, (f.size / 1e6).toFixed(1) + ' MB'), st));
    try {
      const u = await api('POST', `/v1/buckets/${encodeURIComponent(bucket)}/uploads`, { filename: f.name, content_type: f.type || undefined, file_size_bytes: f.size });
      const put = await fetch(u.presigned_url, { method: 'PUT', body: f, headers: { 'X-Namespace': NS } });
      if (!put.ok) throw new Error(await put.text());
      st.textContent = 'processing…';
      const c = await api('POST', `/v1/buckets/${encodeURIComponent(bucket)}/uploads/${u.upload_id}/confirm`, { auto_submit_batch: true });
      const w = Object.entries(c.documents_written || {});
      docs += w.reduce((a, [, n]) => a + n, 0);
      st.textContent = (c.batch_status || c.status) + (w.length ? ' · ' + w.map(([k, n]) => `${k} ${n}`).join(', ') : '') + ((c.errors || []).length ? ' · ' + JSON.stringify(c.errors) : '');
      st.className = (c.errors || []).length ? 'err' : 'ok'; ok++;
    } catch (e) { st.textContent = e.message; st.className = 'err'; }
  }
  $('#up-sum').textContent = ` ${ok} of ${files.length} files processed, ${docs} documents written.`;
  $('#up-done').hidden = ok === 0;
}
$('#up-files').onchange = (e) => { uploadFiles([...e.target.files]); e.target.value = ''; };
$('#drop').ondragover = (e) => { e.preventDefault(); $('#drop').classList.add('over'); };
$('#drop').ondragleave = () => $('#drop').classList.remove('over');
$('#drop').ondrop = (e) => { e.preventDefault(); $('#drop').classList.remove('over'); uploadFiles([...e.dataTransfer.files]); };

// ---- one click from a template link: /ui/?manifest=<url or path> applies it, then opens Upload --------------
async function applyFromLink() {
  const m = new URLSearchParams(location.search).get('manifest'); if (!m) return false;
  history.replaceState(null, '', location.pathname + '#/upload');
  // any site can link here, and a manifest can run code on this machine: nothing is fetched or applied before a yes
  if (!confirm(`Apply the manifest at ${m}?\n\nA manifest can run code on this machine. Apply only one you trust.`)) return false;
  try {
    const text = await (await fetch('/ui/manifest?url=' + encodeURIComponent(m))).text();
    yaml.value = text; gutter();
    const r = await api('POST', '/v1/manifest/apply', text, true);
    showApply(r, 'applied from ' + m);
    const nsr = r.resources.find((x) => x.resource_type === 'namespace');
    await loadNamespaces(nsr?.name);
  } catch (e) { $('#apply-out').innerHTML = `<div class="err">${esc(e.message)}</div>`; location.hash = '#/designer'; }
  return true;
}

// The name after a view in the address: #/run/<retriever>, #/browse/<collection>.
const hashName = (view) => decodeURIComponent((location.hash.match(new RegExp(`^#/${view}/(.+)`)) || [])[1] || '');
async function route() {
  clearTimeout(EXP_TIMER);
  const v = (location.hash.match(/#\/(\w+)/) || [, 'designer'])[1];
  document.querySelectorAll('.view').forEach((x) => x.classList.toggle('on', x.id === v));
  document.querySelectorAll('nav a').forEach((x) => x.classList.toggle('on', x.dataset.view === v));
  if (v === 'run') await loadRun();
  if (v === 'trials') await loadTrials(decodeURIComponent((location.hash.match(/#\/trials\/(.+)/) || [])[1] || ''));
  if (v === 'explore') await loadExperiments((location.hash.match(/#\/explore\/(.+)/) || [])[1]);
  if (v === 'browse') await loadBrowse();
  if (v === 'upload') await loadUpload();
  if (v === 'walkthrough') await loadWalk(+hashName('walkthrough'));
}
window.addEventListener('hashchange', route);
window.addEventListener('resize', () => { clearTimeout(window._rz); window._rz = setTimeout(() => drawGraph(), 150); });
(async () => {
  await loadNamespaces();
  await applyFromLink();
  if (NS && $('#live').checked) { try { yaml.value = await api('GET', '/v1/manifest/export?seed=false'); } catch {} }
  if (!yaml.value && !NS && $('#live').checked) yaml.value = '# Live: waiting for a namespace.\n# Apply a manifest here, or let an agent build one over MCP, and it appears as it is made.\n';
  if (!yaml.value) yaml.value = localStorage.getItem('minipeek.yaml') || (await api('GET', '/ui/example'));
  // the Walkthrough link shows only when a file is configured, and the page then opens on it
  try { if ((await walkSteps()).steps.length) { $('nav a[data-view="walkthrough"]').hidden = false; if (!location.hash) location.hash = '#/walkthrough'; } } catch {}
  gutter(); drawGraph(); follow(); route();
})();
