"""Check the public static site's local links and data without browser tooling."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote
import csv, json, math
import hashlib

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'docs'


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []; self.ids = set()

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if 'id' in d: self.ids.add(d['id'])
        for key in ('href', 'src', 'data-zoom'):
            if d.get(key): self.links.append(d[key])


def main():
    pages = {}
    for p in SITE.glob('*.html'):
        parser = Links(); parser.feed(p.read_text('utf-8')); pages[p.resolve()] = parser
    assert pages, 'No project pages'
    for p, page in pages.items():
        for value in page.links:
            u = urlsplit(value)
            if u.scheme or u.netloc: continue
            assert not u.path.startswith('/'), ('Project-site paths must be relative', value)
            dest = (p.parent / unquote(u.path)).resolve() if u.path else p
            assert dest.is_relative_to(SITE.resolve()) and dest.is_file(), ('Missing local link', p.name, value)
            assert dest.suffix.lower() != '.pdf', 'Manuscript PDFs must not be published'
            if u.fragment and dest in pages: assert u.fragment in pages[dest].ids, ('Missing anchor', value)
    data = json.loads((SITE / 'data/site.json').read_text('utf-8'))
    embedded = (SITE / 'data/site-data.js').read_text('utf-8')
    assert embedded.startswith('window.BIFACTMEM_DATA = ') and embedded.rstrip().endswith(';')
    assert json.loads(embedded.removeprefix('window.BIFACTMEM_DATA = ').rstrip().removesuffix(';')) == data
    for group in ('development', 'independent', 'transfer'):
        assert data[group]
        for r in data[group]:
            assert r['questions'] == 2 * r['sources']
            assert all(math.isfinite(r[k]) and 0 <= r[k] <= 100 for k in ('em', 'f1', 'joint'))
            assert math.isfinite(r['added_tokens']) and r['added_tokens'] >= 0
    assert {r['dataset'] for r in data['transfer']} == {'vtc', 'qwen25', 'mistral7b'}
    for p in (ROOT / 'results').glob('*.csv'):
        assert p.read_bytes() == (SITE / 'data' / p.name).read_bytes(), ('CSV copies differ', p.name)
    provenance = json.loads((ROOT / 'provenance/source_manifest.json').read_text('utf-8'))
    for name, expected in provenance['aggregate_sources'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, ('Audited CSV source differs', name)
    figures = data.get('figures', [])
    assert len(figures) == 5 and len({f['id'] for f in figures}) == 5
    for figure in figures:
        for key in ('src', 'png'):
            asset = (SITE / figure[key]).resolve()
            assert asset.is_relative_to(SITE.resolve()) and asset.is_file(), ('Missing experimental figure', figure['id'], key)
        assert figure['src'].endswith('.svg') and figure['png'].endswith('.png')
        assert figure['caption'].strip() and figure['alt'].strip()
    figure_manifest = json.loads((ROOT / 'provenance/experiment_figures.json').read_text('utf-8'))
    for entry in figure_manifest['figures']:
        for name, expected in entry['files'].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, ('Figure content differs', name)
    ablation = json.loads((ROOT / 'provenance/ablation_plot.json').read_text('utf-8'))
    assert ablation['source_sha256'] == hashlib.sha256((ROOT / ablation['source']).read_bytes()).hexdigest()
    with (ROOT / ablation['source']).open(encoding='utf-8-sig', newline='') as f:
        cells = {(r['method'], int(r['budget'])): r for r in csv.DictReader(f)}
    assert len(ablation['points']) == 27
    for point in ablation['points']:
        expected = float(cells[point['method'], point['budget']][point['metric']])
        if point['metric'] in ('strict_em', 'both_correct_rate'): expected *= 100
        assert abs(expected - point['display_value']) < 1e-9, ('Plotted ablation value differs', point)
    assert not list(SITE.rglob('*.pdf'))
    print(f'Validated {len(pages)} pages, {len(figures)} experimental figures, all 27 ablation plot values, all CSV copies and {sum(len(data[k]) for k in ("development","independent","transfer"))} measured rows.')


if __name__ == '__main__': main()
