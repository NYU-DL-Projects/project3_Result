"""Regenerate the six LaTeX table bodies using the frozen runs. No GPU required."""
import argparse

from evidence import Evidence, HERE, KS, fmt, group


def bold(value):
    return r'\textbf{' + value + '}'


def key(value):
    return r'\key{' + value + '}'


def row(*values):
    return ' & '.join(map(str, values)) + r' \\'


def baselines(e):
    conditions = [(0, 0, 'Perfect alignment'), (1, 9, r'99\% aligned, \(K=9\)'),
                  (90, 9, r'Independent, \(K=9\)')]
    for p, k, name in conditions:
        val = group(e.val, p, k)
        test = group(e.test, p, k)
        mean = fmt(test.all_colors.mean())
        yield row(name, fmt(val.aligned.mean()), fmt(val.all_colors.mean()),
                  fmt(test.aligned.mean()), bold(mean) if p == 90 else mean,
                  fmt(test.all_ten.mean()))


def diversity(e):
    for k in KS:
        sample = group(e.test, 5, k, 10)
        mean = fmt(sample.probe.mean())
        consistent = fmt(sample.all_ten.mean())
        if k == 6:
            mean, consistent = bold(r'\color{Accent}'+mean), bold(consistent)
        yield row(k, mean + r' \(\pm\) ' + fmt(sample.probe.std()),
                  fmt(sample.aligned.mean()), fmt(sample.worst_probe.mean()),
                  fmt(sample.all_colors.mean()), fmt(sample.flip.mean()), consistent)


def placement(e):
    names = ['Single at +1', 'Single at +6', 'Concentrated', 'Spread']
    for arm, label in zip('ABCD', names):
        models = e.ring[e.ring.arm == arm]
        counts = e.counts[models.index[0]][1:7]
        left = models.offset_7.mean()
        center = fmt(models.center.mean())
        yield row(arm + r' \enspace ' + label, *counts,
                  r'\(<0.01\)' if 0 < left < .01 else fmt(left),
                  key(center) if arm in 'CD' else center, fmt(models.offset_9.mean()))


def weighting(e):
    for p in (1, 5):
        if p == 5:
            yield r'\midrule'
        for k in KS:
            ce = group(e.test, p, k).probe
            weighted = group(e.test, p, k, method='weighted').probe
            gain = fmt((weighted-ce).mean())
            gain = gain if gain.startswith('-') else '+'+gain
            mean = fmt(weighted.mean())
            yield row(str(p)+r'\%', k, fmt(ce.mean()), bold(mean) if (p,k)==(5,6) else mean,
                      bold(gain) if (p,k)==(1,3) else gain)


def architecture(e):
    for model, label in [('prkan','PRKAN'), ('mlp','MLP'), ('cnn','CNN'), ('vit','Small ViT')]:
        groups = [group(e.val, 5, k, model=model) for k in KS]
        params, = set(int(count) for g in groups for count in g.params)
        means = [fmt(g.probe.mean()) for g in groups]
        if model == 'cnn':
            means[-1] = bold(means[-1])
        gain = fmt((groups[-1].probe - groups[0].probe).mean())
        yield row(label, f'{params:,}', *means, gain if gain.startswith('-') else '+'+gain)


def hues(e):
    for k, sample in e.hues.groupby('k'):
        decorate = key if k == 6 else str
        yield row(k, fmt(sample.original.mean()), decorate(fmt(sample.midpoint.mean())),
                  decorate(fmt(sample.midpoint_all_ten.mean())), fmt(sample.gray_sum.mean()),
                  fmt(sample.gray_norm.mean()))


TABLES = (baselines, diversity, placement, weighting, architecture, hues)


def build(e, check=False):
    output = HERE / 'tables'
    if not check:
        output.mkdir(exist_ok=True)
    for index, generate in enumerate(TABLES, 1):
        path = output / f'{index:02d}_{generate.__name__}.tex'
        content = '\n'.join(generate(e)) + '\n'
        if check:
            if path.read_text() != content:
                raise ValueError(f'{path.name} differs from recomputed rows')
        else:
            path.write_text(content)
    print('Six report tables ' + ('match predictions and logs.' if check else 'regenerated.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare without writing.')
    build(Evidence(), parser.parse_args().check)
