'use strict';
(() => {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const format = (n) => Number(n).toFixed(2);
  const count = (n) => Number(n).toLocaleString('en-US');
  const announce = (message) => { $('#announcement').textContent = message; };
  let data;
  let dataset = '2wiki-independent';
  const labels = {'2wiki-dev': '2Wiki development', '2wiki-independent': 'New-ID/new-fact 2Wiki', hotpotqa: 'HotpotQA development'};
  const downloads = {'2wiki-dev': 'data/development.csv', '2wiki-independent': 'data/independent.csv', hotpotqa: 'data/development.csv'};

  function rowElement(row) {
    const tr = document.createElement('tr');
    if (row.method === 'bifactmem') tr.className = 'ours-row';
    if (row.reference) tr.className = 'reference-row';
    const method = document.createElement('td');
    method.textContent = row.label;
    if (row.method === 'bifactmem') {
      const badge = document.createElement('span'); badge.className = 'ours-label'; badge.textContent = 'ours'; method.append(badge);
    }
    tr.append(method);
    for (const key of ['em', 'f1', 'joint', 'added_tokens']) {
      const cell = document.createElement('td'); cell.textContent = format(row[key]); tr.append(cell);
    }
    return tr;
  }

  function renderResults() {
    const select = $('#budget-select');
    const budget = Number(select.value);
    const raw = dataset === '2wiki-independent' ? data.independent : data.development.filter(r => r.dataset === dataset);
    const available = new Set(raw.filter(r => !r.reference).map(r => r.budget));
    for (const option of select.options) option.disabled = !available.has(Number(option.value));
    if (!available.has(budget)) select.value = String([...available].sort((a, b) => a - b)[0]);
    const current = Number(select.value);
    const constrained = raw.filter(r => !r.reference && r.budget === current).sort((a, b) => b.em - a.em || a.added_tokens - b.added_tokens);
    const references = raw.filter(r => r.reference && (r.budget === null || r.budget === 0 || r.budget === current));
    const body = $('#results-body'); body.replaceChildren(...constrained.map(rowElement));
    if (references.length) {
      const tr = document.createElement('tr'); tr.className = 'reference-separator';
      const td = document.createElement('td'); td.colSpan = 5; td.textContent = 'Reference conditions · full source CoT is not budget constrained'; tr.append(td); body.append(tr);
      for (const row of references) body.append(rowElement(row));
    }
    const example = constrained[0];
    $('#cohort-description').textContent = `${labels[dataset]} · ${count(example.sources)} sources · ${count(example.questions)} questions · B = ${current}`;
    $('#download-results').href = downloads[dataset];
    $('#result-note').textContent = 'Joint is the percentage of sources with both questions correct. Rows are ordered by observed EM; highlighted BiFactMem rows identify our method, not statistical significance. Reference conditions are separate.';
    for (const button of $$('[data-dataset]')) button.setAttribute('aria-pressed', String(button.dataset.dataset === dataset));
    announce(`${labels[dataset]}, ceiling ${current}: ${constrained.length} constrained methods shown.`);
  }

  function renderTransfer() {
    const reader = $('#reader-select').value;
    const rows = data.transfer.filter(r => r.dataset === reader).sort((a, b) => b.em - a.em);
    $('#transfer-body').replaceChildren(...rows.map(rowElement));
    const ours = rows.find(r => r.method === 'bifactmem');
    $('#transfer-note').textContent = ours ? `${ours.reader} · 1,108 shared sources · BiFactMem exceeds 128 native added tokens on ${count(ours.over_128_questions)} of 2,216 question prompts.` : '';
  }

  function renderExperiment(id) {
    const figures = data.figures || [];
    const index = figures.findIndex(figure => figure.id === id);
    if (index < 0) return;
    const figure = figures[index];
    const image = $('#experiment-image');
    image.src = figure.src; image.alt = figure.alt;
    $('#experiment-active-title').textContent = figure.title;
    $('#experiment-caption').textContent = figure.caption;
    $('#experiment-index').textContent = `Experiment ${String(index + 1).padStart(2, '0')} / ${String(figures.length).padStart(2, '0')}`;
    $('#experiment-svg').href = figure.src; $('#experiment-png').href = figure.png;
    $('#experiment-zoom').dataset.zoom = figure.src;
    $('#experiment-full-size').dataset.zoom = figure.src;
    for (const button of $$('[data-experiment]')) button.setAttribute('aria-pressed', String(button.dataset.experiment === id));
    announce(`Experimental figure: ${figure.title}.`);
  }

  function applyRepository(url) {
    if (!url) return;
    let parsed;
    try { parsed = new URL(url); } catch { return; }
    if (parsed.protocol !== 'https:' || parsed.hostname !== 'github.com') return;
    for (const link of $$('[data-repository]')) {
      link.href = url; link.textContent = 'Source code ↗'; link.target = '_blank'; link.rel = 'noopener noreferrer';
    }
    $('#citation-code code').textContent = `@software{bifactmem2026,\n  title = {BiFactMem: Budget-Constrained\n    Chain-of-Thought Compression for Future\n    Factual Question Answering},\n  year = {2026},\n  url = {${url}}\n}`;
  }

  const menu = $('.menu-toggle');
  menu.addEventListener('click', () => {
    const expanded = menu.getAttribute('aria-expanded') !== 'true';
    menu.setAttribute('aria-expanded', String(expanded)); $('#navigation').classList.toggle('is-open', expanded);
  });
  for (const link of $$('#navigation a')) link.addEventListener('click', () => {menu.setAttribute('aria-expanded', 'false'); $('#navigation').classList.remove('is-open');});

  for (const button of $$('[data-copy]')) button.addEventListener('click', async () => {
    const value = document.getElementById(button.dataset.copy).textContent;
    try { await navigator.clipboard.writeText(value); button.textContent = 'Copied'; announce('Copied to clipboard.'); }
    catch { announce('Clipboard unavailable. Select the code and copy it manually.'); button.textContent = 'Select code'; const range = document.createRange(); range.selectNodeContents(document.getElementById(button.dataset.copy)); const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range); }
    setTimeout(() => { button.textContent = 'Copy'; }, 1800);
  });

  const dialog = $('#image-dialog'); let opener;
  for (const button of $$('[data-zoom]')) button.addEventListener('click', () => {
    opener = button; $('#dialog-image').src = button.dataset.zoom; dialog.showModal();
  });
  $('#close-dialog').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close(); });
  dialog.addEventListener('close', () => { if (opener) opener.focus(); });

  const dataPromise = window.BIFACTMEM_DATA ? Promise.resolve(window.BIFACTMEM_DATA) : fetch('data/site.json').then(response => { if (!response.ok) throw new Error('Data unavailable'); return response.json(); });
  dataPromise.then(value => {
    data = value; applyRepository(data.repository_url);
    if (Array.isArray(data.authors) && data.authors.length) { $('#author-line').textContent = data.authors.join(' · '); $('#author-line').hidden = false; }
    renderResults(); renderTransfer(); renderExperiment('budget');
    for (const button of $$('[data-dataset]')) button.addEventListener('click', () => {dataset = button.dataset.dataset; renderResults();});
    $('#budget-select').addEventListener('change', renderResults); $('#reader-select').addEventListener('change', renderTransfer);
    for (const button of $$('[data-experiment]')) button.addEventListener('click', () => renderExperiment(button.dataset.experiment));
  }).catch(() => { $('#cohort-description').textContent = 'The interactive dataset could not load. Use the CSV downloads, or serve this directory with a local HTTP server.'; $('#results-body').replaceChildren(); });
})();
