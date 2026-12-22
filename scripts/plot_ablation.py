"""Render the reported three-condition ablation without rerunning experiments."""
from pathlib import Path
import csv, hashlib, json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/ablation.csv'
OUTPUT = ROOT / 'docs/assets/experiments'
CONDITIONS = ('v22_combined', 'no_precision', 'no_auxiliary')


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with SOURCE.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['dataset'] == '2Wiki' and r['method'] in CONDITIONS]
    cells = {(r['method'], int(r['budget'])): r for r in rows}
    budgets = (128, 192, 256)
    assert len(rows) == len(cells) == 9
    assert set(cells) == {(m, b) for m in CONDITIONS for b in budgets}
    assert all(int(r['sources']) == 1108 and int(r['facts']) == 2216 for r in rows)
    with (ROOT / 'results/development.csv').open(encoding='utf-8-sig', newline='') as f:
        full = {int(r['budget']): r for r in csv.DictReader(f)
                if r['dataset'] == '2Wiki' and r['method'] == 'v22_combined'}
    for b in budgets:
        for key in ('strict_em', 'f1', 'both_correct_rate', 'mean_incremental_tokens'):
            assert abs(float(cells['v22_combined', b][key]) - float(full[b][key])) < 1e-10

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.labelsize': 10.5, 'axes.titlesize': 11.5, 'axes.titleweight': 'semibold',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9aabb6',
        'axes.labelcolor': '#223547', 'xtick.color': '#405364', 'ytick.color': '#405364',
        'svg.fonttype': 'path', 'svg.hashsalt': 'bifactmem-frozen-ablation-v1',
        'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    fig.suptitle('2Wiki development: component ablation', x=.075, ha='left', y=.985,
                 fontsize=16, color='#20374b', fontweight='semibold')
    fig.text(.075, .905, '1,108 sources / 2,216 future questions  |  three preset token ceilings',
             fontsize=10.5, color='#617484')
    styles = {
        'v22_combined': ('BiFactMem', '#0b5ea8', 'o', '-'),
        'no_precision': ('w/o source precision', '#db7b2b', 's', '--'),
        'no_auxiliary': ('w/o auxiliary evidence', '#8b58ac', '^', '-.')}
    definitions = [
        ('strict_em', '(a) Strict exact match', 'EM (%)', 100, (86, 96)),
        ('both_correct_rate', '(b) Both questions correct', 'Joint (%)', 100, (77, 92)),
        ('mean_incremental_tokens', '(c) Realized input cost', 'Mean added-input tokens', 1, (100, 185))]
    plotted = []
    for ax, (field, title, ylabel, scale, limits) in zip(axes, definitions):
        ax.set_title(title, loc='left', pad=13)
        for method in CONDITIONS:
            label, color, marker, linestyle = styles[method]
            values = [scale * float(cells[method, b][field]) for b in budgets]
            ax.plot(budgets, values, label=label, color=color, marker=marker,
                    linestyle=linestyle, linewidth=2.4 if method == 'v22_combined' else 1.8,
                    markersize=6, markerfacecolor=color if method == 'v22_combined' else 'white',
                    markeredgewidth=1.3, zorder=4 if method == 'v22_combined' else 3)
            for b, value in zip(budgets, values):
                plotted.append({'method': method, 'budget': b, 'metric': field, 'display_value': value})
        ax.set_xticks(budgets); ax.set_xlim(120, 264); ax.set_ylim(limits)
        ax.set_xlabel('Token ceiling', labelpad=9); ax.set_ylabel(ylabel, labelpad=8)
        ax.grid(axis='y', color='#e3eaf0', linewidth=.8); ax.set_axisbelow(True)
        ax.tick_params(axis='both', labelsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(.5, .015), fontsize=10.5, columnspacing=2.8)
    fig.subplots_adjust(left=.075, right=.985, bottom=.205, top=.79, wspace=.32)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    svg, png = OUTPUT / 'ablation.svg', OUTPUT / 'ablation.png'
    fig.savefig(svg, metadata={'Date': None, 'Creator': 'BiFactMem experiment figure generator'})
    fig.savefig(png, dpi=240, metadata={'Software': 'BiFactMem experiment figure generator'})
    plt.close(fig)
    result = {'source': 'results/ablation.csv', 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'dataset': '2Wiki development', 'sources': 1108, 'questions': 2216,
        'conditions': list(CONDITIONS), 'matplotlib_version': matplotlib.__version__,
        'new_inference_performed': False, 'points': plotted,
        'outputs': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in (svg, png)}}
    path = ROOT / 'provenance/ablation_plot.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    gallery_path = ROOT / 'provenance/experiment_figures.json'
    if gallery_path.is_file():
        gallery = json.loads(gallery_path.read_text('utf-8'))
        for entry in gallery['figures']:
            if entry['id'] == 'ablation': entry['files'] = result['outputs']
        gallery['ablation_data_sha256'] = result['source_sha256']
        gallery_path.write_text(json.dumps(gallery, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('Rendered ablation SVG/PNG from nine audited rows; checked', len(plotted), 'plotted values.')


if __name__ == '__main__': main()
