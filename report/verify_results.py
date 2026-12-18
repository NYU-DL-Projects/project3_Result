"""Check the paper and its plotting inputs against original saved observations."""
from hashlib import sha256
import json
import re

import numpy as np
from numpy.testing import assert_array_equal
import pandas as pd

from evidence import CORE, ROOT, Evidence, HERE, KS, MAIN, RING, close, fmt, group, paired
from make_tables import TABLES, build

# IEEE two-column floats can move independently of their discussion.
# Anchor the numerical checks to the eight numbered sections, including
# the abstract with Section I and the acknowledgments with Section VIII.
SOURCE = (HERE/'report.tex').read_text()
front, *SECTIONS = re.split(r'(?m)^\\section\{', SOURCE)
SECTIONS[0] = front + SECTIONS[0]


def reported(section, *strings):
    """A changed estimate should invalidate the corresponding printed number."""
    for value in strings:
        pattern = r'(?<![\d.])' + re.escape(str(value)) + r'(?!\d)'
        if not re.search(pattern, SECTIONS[section - 1]):
            raise ValueError(f'Section {section} is missing the recomputed value {value}')


def interval(section, gains, show_sd=False):
    mean, sd, low, high = paired(gains)
    reported(section, fmt(mean), fmt(low), fmt(high))
    if show_sd:
        reported(section, fmt(sd))
    return f'{mean:+.2f} pp [{low:.2f}, {high:.2f}]'


def quantities(e):
    """Sections I–IV, including the comparisons with different numbers of seeds."""
    val, test = e.val, e.test
    entropies = []
    for k in KS:
        g = group(val, 5, k, 10)
        h = -.95*np.log(.95) - .05*np.log(.05/k)
        close(g.entropy, h)
        entropies.append(h)
        reported(2, fmt(h, 3))
        for name in val.index[(val.p == 5) & (val.k == k) & (val.method == 'ce')]:
            assert_array_equal(e.counts[name][:k+1], [4560] + [240//k]*k)
    reported(2, fmt(100*(entropies[-1]/entropies[0]-1), 0))
    base = group(test, 90, 9).all_colors - group(test, 1, 9).all_colors
    reported(3, fmt(base.mean()), fmt(base.std()))
    largest = group(test, 20, 1)
    small = group(test, 1, 6).probe
    reported(3, fmt(largest.shared_alt.mean()), fmt(largest.probe.mean()), fmt(small.mean()))
    for rate in (5, 10):
        interval(3, small - group(test, rate, 1).probe)
    pairs = pd.read_csv(MAIN/'primary_pairs.csv').sort_values('seed')
    assert_array_equal(pairs.seed, range(10))
    for k in KS:
        close(pairs[f'K{k}_pct'], group(test, 5, k, 10).probe)
    low = group(test, 5, 1, 10)
    high = group(test, 5, 6, 10)
    diff = high.probe - low.probe
    close(diff, pairs.K6_minus_K1_pp)
    ref = pd.read_csv(MAIN/'paired.csv').set_index(['comparison', 'metric'])
    row = ref.loc[('5% K6 minus K1', 'probe')]
    close(paired(diff), row[['mean_pp','sd_pp','ci95_low_pp','ci95_high_pp']].to_numpy(float))
    assert (diff > 0).all()
    reported(1, fmt(low.probe.mean()), fmt(high.probe.mean()), fmt(high.all_ten.mean()))
    interval(1, diff)
    print('Official paired gain:', interval(4, diff, show_sd=True))
    reported(4, fmt(diff.min()), fmt(diff.max()), fmt((low.aligned-high.aligned).mean()),
             fmt(high.flip.mean()))
    reported(8, fmt(diff.mean()))
    interval(4, group(val, 5, 6, 10).probe - group(val, 5, 1, 10).probe)
    start, quantity, diversity = [group(val, p, k).probe for p, k in [(5,1),(20,1),(5,6)]]
    gains = diversity - quantity
    assert (gains > 0).all()
    reported(4, *(fmt(x.mean()) for x in [start, quantity, diversity, quantity-start, diversity-start]),
             *(fmt(x) for x in gains), fmt(gains.mean(), 1))
    print('Diversity vs. four times the exceptions:', fmt(gains.mean(), 1), 'pp')


def colors(e):
    """Reconstruct error categories and adjacency using the actual per-seed palettes."""
    y = e.labels['test']
    pred = e.examples[6, 0][0]
    first = np.flatnonzero((y == 0) & (pred[0] == y) & (pred[7:] != y).any(0))[0]
    assert first == 13
    assert_array_equal(pred[:, first], [0]*9+[9])
    reported(5, 'index 13', r'+9\to 9')
    source = e.folders['p5_k6_prkan_ce_s0']/'test_failures.png'
    assert source.read_bytes() == (HERE/'figures/failure_examples.png').read_bytes()

    rows = []
    for (k, seed), (pred, palette) in e.examples.items():
        assert_array_equal(palette, e.examples[1, seed][1])
        rgb = palette.astype(float)
        distances = np.linalg.norm(rgb[:, None] - rgb[None, :], axis=2)
        # Each hue has exactly two closest distinct neighbors.
        near = np.argsort(distances, axis=1)[:, 1:3]
        for d in range(10):
            for j in (7, 8, 9):
                owner = (d+j) % 10
                guess = pred[j, y == d]
                seen = [int((c-d) % 10) for c in near[owner] if (c-d) % 10 <= k]
                rows.append(dict(k=k, seed=seed, digit=d, offset=j,
                                 correct=100*np.mean(guess == d), owner=100*np.mean(guess == owner),
                                 other=100*np.mean((guess != owner) & (guess != d)),
                                 neighbors=len(seen), single=seen[0] if len(seen)==1 else -1))
    cells = pd.DataFrame(rows)
    assert len(cells) == 900
    counts = cells[cells.neighbors > 0].groupby('k').size()
    reported(5, *counts)
    stats = cells.groupby(['k','seed'])[['correct','owner','other']].mean()
    stats['owner_share'] = 100*stats.owner/(stats.owner+stats.other)
    means = stats.groupby('k').mean()
    ref = pd.read_csv(MAIN/'probe_error_summary.csv').query('p == 5').set_index('k')
    for col in means:
        close(means[col], ref.loc[list(KS), col+'_mean'])
    for k in (1, 6):
        reported(5, *(fmt(v) for v in means.loc[k, ['owner','other','owner_share']]))
    index = ['seed','digit','offset']
    lo, hi = [cells[cells.k == k].set_index(index).sort_index() for k in [1,6]]
    delta = hi.correct - lo.correct

    def gain(mask):
        return delta[mask].groupby(level='seed').mean().mean()

    for adjacent in (False, True):
        mask = (lo.neighbors > 0) == adjacent
        reported(5, mask.sum(), fmt(gain(mask)))
    transitions = pd.read_csv(MAIN/'neighbor_transitions.csv').query('p == 5 and k == 6')
    sizes = []
    for r in transitions.itertuples():
        mask = (lo.neighbors == r.seen_neighbors_k1) & (hi.neighbors == r.seen_neighbors)
        assert mask.sum() == r.cells
        sizes.append(int(r.cells))
        close(gain(mask), r.correct_pp)
    assert sum(sizes) == 300
    reported(5, ', '.join(map(str, sizes[:-1]))+' and '+str(sizes[-1]),
             fmt(gain((lo.neighbors == 0) & (hi.neighbors == 2))))
    for offset in [0, 1]:
        mask = (lo.single == offset) & (hi.single == offset)
        reported(5, mask.sum(), fmt(gain(mask)))
        if offset == 0:
            assert delta[mask].index.get_level_values(0).nunique() == 9
    print('Failure example, error shares and all 300 matched probe cells verified.')


def placement(e):
    scores = e.ring
    # Signed ring steps from offset 8 identify which side each training color is on.
    for run_id, arm in scores.arm.items():
        if arm in ('A', 'B'):
            seen = np.flatnonzero(e.counts[run_id])
            steps = (seen - 8 + 5) % 10 - 5
            assert_array_equal(steps, [2, 3] if arm == 'A' else [2, -2])
            assert min(abs((seen - 7 + 5) % 10 - 5)) == (3 if arm == 'A' else 1)
    reference = pd.read_csv(RING/'placement_paired.csv')
    for metric in ('offset_7','center','offset_9','all_ten'):
        grid = scores.pivot(index='seed', columns='arm', values=metric)
        assert_array_equal(grid.index, range(10,20))
        for left, right in [('D','C'),('B','A'),('D','B')]:
            name = f'{left} minus {right}'
            row = reference[(reference.comparison == name) & (reference.metric == metric)].iloc[0]
            diff = grid[left]-grid[right]
            close(diff, row[[f'seed_{s}' for s in range(10,20)]].to_numpy(float))
            close(paired(diff), [row.mean_pp,row.sd_pp,row.ci95_low_pp,row.ci95_high_pp])
            if name == 'D minus C' and metric == 'center':
                assert (diff > 0).sum() == (diff < 0).sum() == 5
                print('Placement, D minus C:', interval(6, diff, show_sd=True))
            if name == 'B minus A' and metric in ('center','offset_7'):
                interval(6, diff)
    h = scores.groupby('arm').entropy.mean()
    close(h.A, h.B)
    reported(6, *(fmt(v, 3) for v in h))


def weighting(e):
    """Check every pair of seed-matched changes and all five plotted checkpoints."""
    differences, aligned = {}, []
    epochs = [1, 5, 10, 15, 20]
    for p in [1,5]:
        for k in KS:
            ce, weighted = [group(e.test, p, k, method=m) for m in ['ce','weighted']]
            changes = weighted.probe - ce.probe
            assert (changes > 0).all()
            differences[p,k] = changes
            aligned.append((ce.aligned-weighted.aligned).mean())
            hist = {m: np.stack([e.history[f'p{p}_k{k}_prkan_{m}_s{s}'].loc[epochs, 'probe']
                                 for s in range(3)]) for m in ('weighted','ce')}
            lift = hist['weighted']-hist['ce']
            assert (lift[:, -1] < lift[:, 1]).all()
            if (p,k) == (5,6):
                for values in hist.values():
                    reported(7, fmt(values[:,1].mean()), fmt(values[:,-1].mean()))
        assert max(KS, key=lambda k: differences[p,k].mean()) == 3
    reported(7, fmt(min(aligned)), fmt(max(aligned)))
    interval(7, differences[5,6])
    interaction = differences[5,6]-differences[5,1]
    print('Weighting interaction:', interval(7, interaction))
    means = {}
    for model in ('prkan','mlp','cnn','vit'):
        a, b = [group(e.val, 5, k, model=model) for k in (1,6)]
        assert (b.probe - a.probe).mean() > 0
        means[model] = b.probe.mean()
    assert max(means, key=means.get) == 'cnn'
    reported(2, f"{int(group(e.val, 5, 1).params.iloc[0]):,}")


def policy(e):
    """Use all six fine-tuning epochs for each of the four method/rate cells."""
    ties, lifts, counts = [], [], []
    for rate in (1,5):
        for method, control in [('grpo','ft_ce'),('weighted_grpo','ft_weighted')]:
            m = group(e.val, rate, 6, method=method)
            ref = group(e.val, rate, 6, method=control)
            gains = m.probe - ref.probe
            lift = gains.mean()
            lifts.append((lift, method))
            # The paper states the direction in words and prints the magnitude.
            if method == 'grpo':
                assert lift < 0
            else:
                assert lift > 0
                if rate == 1:
                    assert (gains > 0).sum() == 2
            reported(7, fmt(abs(lift)))
            print(f'{rate}% {method} vs {control}: {lift:+.2f} pp')
            logs = [e.history[f'p{rate}_k6_prkan_{method}_s{s}'] for s in range(3)]
            ties.append(np.mean([h.equal_rewards_pct.mean() for h in logs]))
        for seed in range(3):
            route = e.history[f'p{rate}_k6_prkan_gap_route_s{seed}'].routed_pct
            random = e.history[f'p{rate}_k6_prkan_random_route_s{seed}'].routed_pct
            count = round(route.iloc[0]*480)
            close(route*480, count)
            close(random*480, count)
            counts.append(count)
    lift, best = max(lifts)
    assert best == 'weighted_grpo'
    reported(7, fmt(lift), f'{min(counts)}--{max(counts)}',
             f'{fmt(min(ties),0)}--{fmt(max(ties),0)}')
    print(f'GRPO max gain {lift:.2f} pp, ties {min(ties):.2f}–{max(ties):.2f}%, routed {counts}')


def transfer(e):
    results = {}
    for metric in ('midpoint', 'gray_sum', 'gray_norm'):
        scores = e.hues.pivot(index='seed', columns='k', values=metric)
        gains = scores[6] - scores[1]
        assert (gains > 0).all()
        results[metric] = fmt(gains.mean())
        if metric == 'midpoint':
            reported(1, fmt(scores[1].mean()), fmt(scores[6].mean()))
            print('New hues:', interval(8, gains))
    reported(8, *results.values(), fmt(e.hues.query('k == 6').midpoint_all_ten.mean()))


def timing(e):
    # Count each saved training stage once, even if multiple studies reuse it.
    core = sum(e.history[name].elapsed_s.sum() for name in e.test.index)
    total = sum(hist.elapsed_s.sum() for hist in e.history.values())
    epochs = sum(map(len, e.history.values()))
    reported(8, f'{core:,.0f}', len(e.history), f'{epochs:,}', fmt(total / 3600))
    print(f'Training and validation: {core:.2f} s for core runs, '
          f'{total:.2f} s ({total/3600:.2f} GPU-hours) across all runs.')


def check_archive():
    """The manifest covers the frozen inputs, separate from editable analysis code."""
    lines = (ROOT/'SHA256SUMS').read_text().splitlines()
    entries = [line.split('  ', 1) for line in lines]
    assert len(entries) == len({name for _,name in entries}) == 1597
    for digest, name in entries:
        path = ROOT/name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Archived output changed: {name}')
    frozen = HERE.parent/'docs/provenance/frozen_08.ipynb.json'
    release = json.loads((CORE/'core_release.json').read_text())
    assert sha256(frozen.read_bytes()).hexdigest() == release['notebook_08_sha256']
    val = (CORE/'validation/all_runs.csv').read_bytes()
    assert sha256(val).hexdigest() == release['validation_reference_sha256']
    test = json.loads((CORE/'test/manifest.json').read_text())
    assert test['studies'] == [1,2,3,4] and test['split'] == 'test'
    assert test['ids'] == release['validation_manifest']['ids']
    assert set(test['ids']) == set(release['checkpoint_sha256'])

    def source(path):
        cells = json.loads(path.read_text())['cells']
        return [''.join(c['source']) for c in cells if c['cell_type'] == 'code']

    before = source(frozen)
    assert 'OPEN_TEST = False' in before[0]
    before[0] = before[0].replace('OPEN_TEST = False', 'OPEN_TEST = True')
    assert before == source(CORE/'official_execution.ipynb.json')
    print(f'Checked {len(entries):,} file hashes and the frozen evaluation code.')


def verify():
    assert len(SECTIONS) == 8
    check_archive()
    e = Evidence()
    print('Checked 211 validation histories, 3,632 epochs, 102 test runs and 30 transfer models.')
    build(e, check=True)
    for i, name in enumerate(TABLES, 1):
        assert f'tables/{i:02d}_{name.__name__}.tex' in SOURCE
    for check in (quantities, colors, placement, weighting, policy, transfer, timing):
        check(e)
    print('Verified report statistics from archived results without model inference.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so that all checks execute.')
    verify()
