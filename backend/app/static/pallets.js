/* Pallet screens of the gate page. Loaded by camera.html only when the server has pallets switched on.
   Uses $, api, errText and clear from camera.html. All AI text goes in as plain text, never as HTML. */
window.Pallets = (() => {
  const mk = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids.filter(k => k != null)); return e; };
  const WAIT = 'Picking the sharpest photos and asking the AI to count. This usually takes under a minute.';
  let items = [], current = null, counting = null, runs = [];

  async function call(path, opt) {
    const r = await fetch(api('/pallets' + path), opt), b = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(b.error ? errText(b) : 'Something went wrong (' + r.status + ').');
    return b;
  }
  function say(text, kind = '') { const m = $('plMsg'); m.hidden = !text; m.className = 'pnotice ' + kind; m.textContent = text || ''; }
  const win = (title, tag, ...body) => mk('div', { className: 'win' }, mk('div', { className: 'bar' }, mk('h2', { textContent: title }), tag), mk('div', { className: 'body stack' }, ...body));
  const facts = rows => mk('dl', { className: 'pinfo' }, ...rows.flatMap(([k, v]) => v === '' || v == null ? [] : [mk('dt', { textContent: k }), mk('dd', { textContent: v })]));
  const totalOf = r => r.result.pallets.reduce((s, p) => s + p.estimated_total, 0);
  const costOf = r => r.cost != null ? '$' + r.cost.toFixed(4) : r.provider === 'cheaper' ? 'paid' : 'free tier';

  async function refresh() {
    const d = await call('/videos'); items = d.videos;
    const done = items.filter(v => v.done), known = done.filter(v => v.confirmed != null), right = known.filter(v => v.total === v.confirmed).length;
    $('nPallets').textContent = done.length; $('tPallets').textContent = `${done.length} of ${items.length} counted`;
    $('navCompare').hidden = !d.show_models;
    $('plStatus').textContent = [d.show_models && `Model: ${d.model}` + (d.backup ? `, backup: ${d.backup}` : ''), known.length && `${right} of ${known.length} match the real count`, !d.key_ready && 'No API key yet'].filter(Boolean).join('. ');
    $('plList').replaceChildren(...items.map(v => {
      const b = mk('button', { className: 'vitem', onclick: () => open(v.id) },
        mk('div', {}, mk('b', { textContent: v.done && v.brand ? v.brand : v.name, title: v.name }), mk('small', { textContent: v.done ? `${v.item_type || 'no pallet'} · ${v.name}` : 'Not counted yet' })),
        mk('span', { className: 'n', textContent: v.done ? v.total : '-' }));
      b.setAttribute('aria-current', v.id === current); return b; }));
  }

  function buttons() {
    const v = items.find(x => x.id === current);
    $('plGo').hidden = $('plDel').hidden = !v; $('plDel').disabled = !!counting; $('plGo').disabled = !!counting; $('plGo').textContent = counting ? 'Counting…' : v && v.done ? 'Count again' : 'Count this pallet';
  }

  async function open(id, model) {
    current = id; const v = items.find(x => x.id === id); say(counting === id ? WAIT : '');
    $('plName').textContent = v.name; $('plMeta').textContent = v.size_mb + ' MB'; $('plMedia').hidden = false; $('plPhotos').hidden = true;
    $('plVideo').src = api(`/pallets/videos/${id}/file`); $('plOut').replaceChildren(); buttons();
    [...$('plList').children].forEach((b, i) => b.setAttribute('aria-current', items[i].id === id));
    try {
      const got = await call(`/videos/${id}/results`); if (current !== id) return; runs = got;
      if (runs.length) show(runs.find(r => r.model === model) || runs[0]);
      else $('plOut').replaceChildren(win('Result', null, mk('p', { className: 'note', textContent: 'This video has not been counted yet. Press “Count this pallet”.' })));
    } catch (e) { if (current === id) say(e.message, 'err'); }
  }

  function palletWin(p) {
    const kind = p.item_type === 'other' ? 'item' : p.item_type;
    const layers = [...p.layers].sort((a, b) => b.layer - a.layer).map(l => {
      const cells = mk('div', { className: `cells ${p.item_type} ${l.basis}` }); cells.append(...Array.from({ length: Math.min(l.count, 60) }, () => mk('i')));
      return mk('div', { className: 'layer' }, mk('span', { textContent: 'Layer ' + l.layer }), cells, mk('strong', { textContent: l.count }), mk('span', { className: 'note', textContent: l.note })); });
    const sure = mk('span', { className: 'pill', textContent: p.confidence + ' confidence' }); sure.dataset.c = p.confidence;
    return win('Pallet ' + p.pallet_id, sure,
      mk('div', { className: 'phero' },
        mk('div', {}, mk('div', { className: 'pbig', textContent: p.estimated_total }), mk('div', { className: 'note', textContent: (kind === 'mixed' ? 'mixed items' : kind + 's') + ' in total (estimated)' })),
        mk('div', {}, mk('div', { className: 'pmid', textContent: p.visible_count }), mk('div', { className: 'note', textContent: 'directly visible' }))),
      mk('div', {}, ...layers),
      mk('p', { className: 'note', textContent: 'Top layer first. Solid = the AI saw every item in that layer. Hollow = some items in that layer are hidden behind others, so the AI worked out the number from the stacking pattern.' }),
      facts([['Brand', p.brand], ['Product', p.product], ['Pack size', p.pack_size], ['Colour', p.item_colour], ['How counted', p.counting_notes], ['Stacking', p.stacking],
        ['Wrapping', p.wrapping], ['Damage', p.damage], ['Pallet', p.pallet_base], ['Other text', p.label_text.join(' · ')]]));
  }

  function show(r) {
    const a = r.result, v = items.find(x => x.id === r.video_id) || {}, total = totalOf(r), out = [];
    $('plMeta').textContent = [r.model, r.model && costOf(r), `counted in ${r.seconds} s`, r.analysed_at && (/[Z+]/.test(r.analysed_at) ? dhms(r.analysed_at) : r.analysed_at.replace('T', ' '))].filter(Boolean).join(' · ');
    $('plPhotos').hidden = false; const stamp = encodeURIComponent(r.analysed_at || '');
    $('plStrip').replaceChildren(...r.frames.map((f, i) => { const src = api(`/pallets/videos/${r.video_id}/photos/${i + 1}?t=${stamp}`);
      return mk('a', { href: src, target: '_blank', rel: 'noopener' }, mk('img', { src, alt: `Photo ${i + 1} at ${f.second} seconds`, loading: 'lazy' }), mk('span', { textContent: f.second + ' s' })); }));
    if (r.checks.length) out.push(mk('div', { className: 'pnotice warn', textContent: 'Please check: ' + r.checks.join(' ') }));
    if (r.model) out.push(win('Model', null, mk('div', { className: 'row' }, ...runs.map(x => {
      const b = mk('button', { className: 'pmodel', onclick: () => show(x) }, mk('b', { textContent: `${x.model}: ${totalOf(x)}` }), mk('small', { textContent: `${costOf(x)} · ${x.seconds} s` }));
      b.setAttribute('aria-pressed', x === r); return b; }))));
    out.push(...a.pallets.map(palletWin));
    const input = mk('input', { type: 'number', min: 0, value: v.confirmed ?? '', id: 'truth' }), verdict = mk('span', { className: 'note' });
    const judge = c => { verdict.textContent = c == null ? '' : c === total ? 'Matches the AI.' : `AI is off by ${total > c ? '+' : ''}${total - c}.`; }; judge(v.confirmed);
    const save = mk('button', { className: 'btn sm', textContent: 'Save', onclick: async () => {
      const c = input.value === '' ? null : Number(input.value);
      try { await call(`/videos/${r.video_id}/confirmed`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ count: c }) }); judge(c); refresh(); } catch (e) { say(e.message, 'err'); } } });
    out.push(win('Real count', null, mk('label', { htmlFor: 'truth', textContent: 'Checked by a person' }), mk('div', { className: 'row' }, input, save, verdict)));
    out.push(win('What the video shows', null, mk('p', { textContent: a.summary }),
      facts([['Background', a.background], ['People visible', a.people_visible], ['Image quality', a.image_quality], ['Also noticed', a.other_observations.join(' · ')]]),
      mk('details', {}, mk('summary', { textContent: 'JSON from the AI' }), mk('pre', { textContent: JSON.stringify(a, null, 2) }))));
    $('plOut').replaceChildren(...out); buttons();
  }

  $('plGo').onclick = async () => {
    const id = current; counting = id; buttons(); say(WAIT);
    try { const r = await call(`/videos/${id}/count`, { method: 'POST' }); await refresh(); if (current === id) { counting = null; await open(id, r.model); } }
    catch (e) { if (current === id) say(e.message, 'err'); }
    finally { counting = null; buttons(); }
  };
  $('plDel').onclick = async () => {
    const id = current, v = items.find(x => x.id === id); if (!confirm(`Delete ${v.name} with its photos and results? This cannot be undone.`)) return;
    $('plVideo').removeAttribute('src'); $('plVideo').load();   // let go of the file first
    try { await call('/videos/' + id, { method: 'DELETE' }); current = null; $('plName').textContent = 'Choose a video'; $('plMeta').textContent = ''; $('plMedia').hidden = true; $('plOut').replaceChildren(); buttons(); await refresh(); say(v.name + ' was deleted.'); }
    catch (e) { say(e.message, 'err'); }
  };
  $('plUpload').onclick = () => $('plFile').click();
  $('plFile').onchange = async () => {
    const f = $('plFile').files[0]; if (!f) return; const body = new FormData(); body.append('file', f); say('Uploading ' + f.name + '…');
    try { const r = await call('/videos', { method: 'POST', body }); await refresh(); open(r.id); } catch (e) { say(e.message, 'err'); }
    $('plFile').value = '';
  };

  async function compare() {
    const t = $('cmpTable'); let d;
    try { d = await call('/compare'); await refresh(); } catch (e) { return t.replaceChildren(mk('tbody', {}, mk('tr', {}, mk('td', { textContent: e.message })))); }
    const vids = [...new Set(Object.values(d.models).flatMap(m => Object.keys(m)))], name = Object.fromEntries(items.map(v => [v.id, v.name]));
    $('cmpSpent').textContent = `about $${d.spent.toFixed(2)} used`;
    if (!vids.length) return t.replaceChildren(mk('tbody', {}, mk('tr', {}, mk('td', { className: 'empty', textContent: 'No comparison has been run yet.' }))));
    const cell = (v, model, m) => { if (!m[v]) return mk('td', { className: 'note', textContent: 'not run' });
      const real = d.confirmed[v], n = m[v].total;
      return mk('td', {}, mk('button', { className: 'plink', textContent: n, title: 'Open this answer', onclick: () => { pending = [v, model]; location.hash = '#pallets'; } }),
        mk('div', { className: 'note', textContent: real == null ? 'not confirmed' : n === real ? '✓ correct' : `off by ${n > real ? '+' : ''}${n - real}` })); };
    const row = ([model, m]) => { const rs = Object.values(m), avg = k => rs.reduce((s, r) => s + r[k], 0) / rs.length, known = vids.filter(v => m[v] && d.confirmed[v] != null);
      return mk('tr', {}, mk('td', { textContent: model }), ...vids.map(v => cell(v, model, m)), mk('td', { textContent: known.length ? `${known.filter(v => m[v].total === d.confirmed[v]).length} of ${known.length}` : '-' }),
        mk('td', { textContent: '$' + avg('cost').toFixed(4) }), mk('td', { textContent: avg('seconds').toFixed(0) + ' s' })); };
    const th = (x, title = '') => mk('th', { textContent: x, title }), short = v => (name[v] || v).replace(/^VIDEO-/, '').replace(/\.\w+$/, '');
    t.replaceChildren(mk('thead', {}, mk('tr', {}, th('Model'), ...vids.map(v => th(short(v), name[v] || v)), th('Correct'), th('Cost per video'), th('Time'))),
      mk('tbody', {}, mk('tr', {}, mk('td', { textContent: 'Real count' }), ...vids.map(v => mk('td', { textContent: d.confirmed[v] ?? 'not entered' })), mk('td'), mk('td'), mk('td')), ...Object.entries(d.models).map(row)));
  }

  let pending = null;   // an answer picked in the comparison table
  async function showView() {
    try {
      await refresh(); const [id, model] = pending || []; pending = null;
      if (id) return open(id, model);
      if (!current) { const first = items.find(v => v.done) || items[0]; if (first) open(first.id); }
    } catch (e) { say(e.message, 'err'); }
  }
  refresh().catch(() => {});
  return { show: showView, compare };
})();
