"""Reconstruct report inputs directly from archived predictions, counts and logs."""
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'result'
CORE = ROOT / '08_evaluation/full'
HUES = ROOT / '10_unseen_hues/full/validation'
KS = (1, 3, 6)
RING = ROOT / '09_placement/full/validation'
MAIN = ROOT / '03_diversity/full/test'
ARMS = {'A': (6,0,0,0,0,0), 'B': (0,0,0,0,0,6),
        'C': (1,0,3,0,1,1), 'D': (1,1,1,1,1,1)}


def fmt(value, places=2):
    """Remove floating-point noise before rounding decimal ties away from zero."""
    d = Decimal(str(round(float(value), 10)))
    return str(d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def close(actual, expected):
    assert_allclose(actual, expected, rtol=0, atol=1e-9)


def paired(gains):
    gains = np.asarray(gains)
    mean, sd = gains.mean(), gains.std(ddof=1)
    half = t.ppf(.975, len(gains)-1) * sd / np.sqrt(len(gains))
    return np.array([mean, sd, mean-half, mean+half])


def group(frame, p, k, n=3, method='ce', model='prkan'):
    """Use the same seed IDs in both arms, even when some conditions have extra runs."""
    ids = [f'p{p:g}_k{k}_{model}_{method}_s{s}' for s in range(n)]
    return frame.loc[ids].set_index('seed', verify_integrity=True).sort_index()


def design(folder, cfg):
    table = pd.read_csv(folder/'pair_counts.csv', index_col=0).to_numpy()
    assert table.shape == (10, 10) and (table >= 0).all()
    assert (table.sum(1) == 4800).all() and (table.sum(0) == 4800).all()
    offsets = np.stack([np.roll(row, -d) for d, row in enumerate(table)])
    assert (offsets == offsets[0]).all()
    row = offsets[0]
    assert row[0] == 4800 - round(48*cfg['p'])
    if 'counts' in cfg:
        assert_array_equal(row[1:7], np.array(cfg['counts'])*40)
    else:
        assert_array_equal(np.flatnonzero(row[1:]), np.arange(cfg['k']))
    if cfg['k'] < 9:
        assert not row[7:].any()
    q = row[row > 0] / 4800
    return row, -np.dot(q, np.log(q))


def score(path, split, runtime, labels, exemplars, cfg):
    """Macro-average the 100 cells. All-ten success counts individual images."""
    with np.load(path/(split+'.npz'), allow_pickle=False) as a:
        pred, y, colors = a['pred'], a['truth'], a['palette']
        assert pred.shape == (10, len(y)) and np.isin(pred, np.arange(10)).all()
        assert_array_equal(labels.setdefault(split, y), y)
        assert_array_equal(colors, np.float32(runtime['palette']))
        good = pred == y
        cells = 100*np.stack([good[:, y == d].mean(1) for d in range(10)])
        close(cells, a['by_digit_offset'])
    if split == 'test' and cfg['p'] == 5 and cfg['method'] == 'ce':
        exemplars[cfg['k'], cfg['seed']] = (pred, colors)
    flip = pred[7:] != pred[0]
    return dict(aligned=cells[:, 0].mean(), shared_alt=cells[:, 1].mean(),
                all_colors=cells.mean(), probe=cells[:, 7:].mean(),
                worst_probe=cells[:, 7:].min(), all_ten=100*good.all(0).mean(),
                flip=100*np.mean([flip[:, y == d].mean() for d in range(10)]),
                offset_7=cells[:, 7].mean(), center=cells[:, 8].mean(),
                offset_9=cells[:, 9].mean())


def check_rows(frame, csv, exact=False):
    saved = pd.read_csv(csv).set_index('id', verify_integrity=True)
    if exact:
        assert set(saved.index) == set(frame.index), csv
    metrics = ['p', 'k', 'seed', 'aligned', 'shared_alt', 'all_colors', 'probe',
               'worst_probe', 'flip', 'offset_7', 'center', 'offset_9', 'all_ten']
    columns = [col for col in metrics if col in saved]
    close(frame.loc[saved.index, columns].to_numpy(float), saved[columns].to_numpy(float))
    for name in ('model', 'method', 'arm'):
        if name in saved:
            assert_array_equal(frame.loc[saved.index, name], saved[name])


class Evidence:
    def __init__(self):
        if not __debug__:
            raise RuntimeError('Run with assertions enabled (omit -O).')
        self.folders = {p.parent.name: p.parent for p in ROOT.glob('*/full/*/validation.npz')}
        assert len(self.folders) == 211
        self.hashes = json.loads((CORE/'core_release.json').read_text())['checkpoint_sha256']
        self.labels, self.examples, self.history, self.counts = {}, {}, {}, {}
        records = {'validation': {}, 'test': {}}
        for name, folder in sorted(self.folders.items()):
            config = json.loads((folder/'config.json').read_text())
            cfg = config['run']
            meta = json.loads((folder/'runtime.json').read_text())
            hist = pd.read_csv(folder/'history.csv').set_index('epoch', verify_integrity=True)
            assert config['split_seed'] == 181 and config['n_train'] == 48000
            assert config['n_val'] == 4000 and config['batch'] == 256
            warm_or_full = cfg['method'] in ('warm', 'ce', 'weighted')
            assert config['lr'] == (.001 if warm_or_full else .0003)
            assert config['epochs'] == (20 if cfg['method'] in ('ce','weighted') else 6)
            assert config['decay'] == .0001
            assert meta['updates_per_epoch'] == 188
            assert_array_equal(hist.index, range(1, config['epochs']+1))
            self.history[name] = hist
            self.counts[name], entropy = design(folder, cfg)
            assert (folder/'test.npz').is_file() == (name in self.hashes)
            for split in ('validation', 'test') if name in self.hashes else ('validation',):
                metrics = score(folder, split, meta, self.labels, self.examples, cfg)
                if split == 'validation':
                    close(hist.iloc[-1]['probe'], metrics['probe'])
                data = dict(**cfg, **metrics, entropy=entropy, params=meta['params'])
                if 'counts' in cfg:
                    data['arm'] = next(a for a, c in ARMS.items() if list(c) == cfg['counts'])
                records[split][name] = data
        val = pd.DataFrame.from_dict(records['validation'], orient='index')
        self.val, self.ring = val[val.arm.isna()], val[val.arm.notna()]
        self.test = pd.DataFrame.from_dict(records['test'], orient='index')
        assert [len(x) for x in (self.val, self.ring, self.test)] == [171, 40, 102]
        assert sum(map(len, self.history.values())) == 3632
        assert_array_equal(self.labels['validation'], np.repeat(np.arange(10), 400))
        assert len(self.labels['test']) == 10000
        for split, frame in [('test', self.test), ('validation', self.val)]:
            folder = CORE/split
            ids = json.loads((folder/'manifest.json').read_text())['ids']
            assert len(ids) == len(frame) and set(ids) == set(frame.index)
            check_rows(frame, folder/'all_runs.csv', exact=True)
            for path in ROOT.glob('0[1-7]_*/full/'+split+'/runs.csv'):
                check_rows(frame, path)
        check_rows(self.ring, RING/'placement_scores.csv', exact=True)
        self.hues = self.hue_scores()

    def hue_scores(self):
        ids = [f'p5_k{k}_prkan_ce_s{s}' for s in range(10) for k in KS]
        meta = json.loads((HUES/'manifest.json').read_text())
        assert meta['ids'] == ids and meta['split'] == 'validation' and meta['epoch'] == 20
        with np.load(HUES/'predictions.npz', allow_pickle=False) as a:
            pred, y, colors = a['pred'], a['truth'], a['colors']
            assert_array_equal(a['run_ids'], ids)
            assert_array_equal(y, self.labels['validation'])
            assert a['ids'].shape == (4000,) and len(np.unique(a['ids'])) == 4000
        assert pred.shape == (30, 22, 4000) and np.isin(pred, range(10)).all()
        phase = 2*np.pi*((np.arange(10)[:, None]+.5)/10 + np.arange(3)/3)
        assert_allclose(colors[:10], .5+.46*np.cos(phase), atol=1e-7)
        assert_allclose(colors[10:], np.repeat([[.5], [np.sqrt(.25+.46**2/2)]], 3, axis=1))
        for name, p in zip(ids, pred):
            with np.load(self.folders[name]/'validation.npz', allow_pickle=False) as a:
                assert_array_equal(p[:10], a['pred'])
            assert meta['weights_and_original_prediction_sha256'][name] == [
                self.hashes[name], sha256(p[:10].tobytes()).hexdigest()]
        good = pred == y
        views = dict(original=good[:, :10], probe=good[:, 7:10], midpoint=good[:, 10:20],
                     gray_sum=good[:, 20], gray_norm=good[:, 21],
                     original_all_ten=good[:, :10].all(1), midpoint_all_ten=good[:, 10:20].all(1))
        rows = pd.DataFrame({k: 100*v.reshape(30, -1).mean(1) for k,v in views.items()}, index=ids)
        rows[['seed', 'k']] = self.val.loc[ids, ['seed', 'k']]
        runs = pd.read_csv(HUES/'runs.csv').set_index('id', verify_integrity=True)
        assert_array_equal(rows.index, runs.index)
        close(rows.to_numpy(), runs[rows.columns].to_numpy())
        summary = pd.read_csv(HUES/'summary.csv').set_index('k').loc[list(KS)]
        pairs = pd.read_csv(HUES/'paired.csv').set_index('metric')
        for key in views:
            values = rows.pivot(index='seed', columns='k', values=key)
            close(values.mean(), summary[key+'_mean'])
            close(values.std(), summary[key+'_std'])
            change = values[6] - values[1]
            row = pairs.loc[key]
            close(change, row[[f'seed_{s}' for s in range(10)]])
            close(paired(change), row[['mean_pp','sd_pp','ci_low','ci_high']])
            assert int((change > 0).sum()) == row.positive
        return rows
