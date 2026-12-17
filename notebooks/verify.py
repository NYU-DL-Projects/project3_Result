"""Offline checks for the notebooks and protocol. No Drive access or model training."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import study as s


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_standalone_notebooks(self):
        for i, slug in enumerate(s.STUDIES, 1):
            book = nbformat.read(Path(__file__).with_name(slug + '.ipynb'), as_version=4)
            nbformat.validate(book)
            code = [c for c in book.cells if c.cell_type == 'code']
            # Saved Colab runs can contain plots and tables. Reject execution errors.
            self.assertFalse(any(o.output_type == 'error' for c in code for o in c.outputs))
            self.assertEqual(any('x_test' in c.source for c in code), i == 8)
            for mode in ('smoke','full'):
                module = types.ModuleType('_preview_' + slug)
                with self.subTest(slug=slug,mode=mode), patch.dict(sys.modules,{module.__name__:module}), \
                        redirect_stdout(io.StringIO()), patch('urllib.request.urlopen',side_effect=AssertionError):
                    for j, c in enumerate(code):
                        source = c.source
                        if j == 0:
                            source = source.replace('PREVIEW_ONLY = False','PREVIEW_ONLY = True')
                            source = f"MODE = '{mode}'\n" + source.split('\n',1)[1]
                        exec(compile(source, slug + '/' + c.id, 'exec'), module.__dict__)
                    expected = (1,2,3,4) if i == 8 else (i,)
                    keys = dict.fromkeys(r.key for study in expected for r in s.plan(study,mode))
                    self.assertEqual([r.key for r in module.RUNS],list(keys))
                    self.assertNotIn('DATA',module.__dict__)
                    self.assertNotIn('ROOT',module.__dict__)
                    self.assertEqual(hasattr(module,'fit'),i != 8)
                    self.assertEqual(hasattr(module,'rollout'),i in (5,6))
                    self.assertEqual(hasattr(module,'distance_report'),i in (3,8))
                    self.assertEqual(hasattr(module,'confidence_report'),i in (6,8))
                    self.assertEqual(hasattr(module,'all_ten_report'),i == 8)
                    self.assertEqual(hasattr(module,'error_report'),i == 8)
                    self.assertEqual(hasattr(module,'placement_report'),i == 9)
                    self.assertNotIn('VIEWS',module.__dict__)

    def test_unseen_hues_preview(self):
        notebook = Path(__file__).with_name('10_unseen_hues.ipynb')
        book = nbformat.read(notebook, as_version=4)
        nbformat.validate(book)
        context = {}
        with redirect_stdout(io.StringIO()), patch('torch.cuda.is_available', return_value=False):
            for c in book.cells:
                if c.cell_type == 'code':
                    code = c.source.replace("PREVIEW_ONLY = False", "PREVIEW_ONLY = True")
                    self.assertNotIn('x_test', code)
                    self.assertNotIn('OPEN_TEST', code)
                    exec(compile(code, notebook.name, 'exec'), context)
        self.assertNotIn('DEVICE', context)
        self.assertNotIn('ROOT', context)
        path = notebook.parents[1]/'result/10_unseen_hues/full/validation'
        self.assertEqual(s.read_json(path/'manifest.json')['weights_and_original_prediction_sha256'],
                         context['LOCKED'])
        with np.load(path/'predictions.npz', allow_pickle=False) as f:
            np.testing.assert_array_equal(context['NEW'], f['colors'])
            frames = context['tables'](f['pred'], f['truth'])
        for key, frame in zip(('runs','summary','paired'), frames):
            pd.testing.assert_frame_equal(frame, pd.read_csv(path/(key+'.csv')))

    def test_baseline_predictions_and_distances(self):
        root = Path(__file__).resolve().parents[1]
        runs = s.plan(1,'full')
        views = s.read_views(root,'full',runs,'validation')
        scores = pd.read_csv(root/'result/01_baselines/full/validation/runs.csv')
        combined, summary = s.all_ten_tables(scores,views)
        self.assertEqual(len(combined),9)
        np.testing.assert_allclose(summary.sort_values('p').all_ten_mean,
                                   [0,13.325,93.20833333333333])
        for k, count in [(1,42),(3,69),(6,90)]:
            n = sum(s.probe_geometry(v['palette'],tuple(range(1,k+1))).adjacent.sum()
                    for r,v in views.items() if r.k == 0)
            self.assertEqual(n,count)
        with self.assertRaises(ValueError):
            s.read_views(root,'smoke',runs,'test')

    def test_paired_distance_masks(self):
        reference = np.arange(100).reshape(10,10)/2
        palette, _, _ = s.assignment(torch.arange(10).repeat_interleave(1200),s.Run(5,1,0))
        views = {s.Run(5,k,0):dict(palette=palette.numpy(),truth=np.arange(10),
                                   by_digit_offset=reference+k) for k in s.KS}
        cells, coverage, paired, summary = s.distance_tables(views)
        self.assertEqual(len(cells),90)
        self.assertEqual(coverage.adjacent_pairs.tolist(),[11,24,30])
        self.assertEqual(paired.pairs.tolist(),[19,11,19,11])
        self.assertEqual(summary.mean_pp.tolist(),[2,2,5,5])
        self.assertTrue(summary.sd_pp.isna().all())

    def test_confident_errors_and_corrections(self):
        views = {r:dict(truth=np.array([1,1]),pred=np.ones((10,2)),gap=np.zeros((10,2)),
                        palette=np.zeros((10,3))) for r in s.plan(6,'smoke')}
        warm = views[s.Run(5,6,0,'warm')]
        warm['pred'][7:9] = 2
        warm['gap'][7:9] = [[0.9,0.99],[0.1,0.3]]
        warm['pred'][1] = 0  # Outside the common probe.
        route = views[s.Run(5,6,0,'gap_route')]
        route['pred'][7,0] = 0  # Still wrong, with lower confidence.
        runs, _ = s.confidence_tables(views)
        by_method = runs.set_index('method')
        self.assertEqual(by_method.loc['warm','confident_errors'],2)
        self.assertEqual(by_method.loc['warm','close_share_of_errors_pct'],25)
        self.assertAlmostEqual(by_method.loc['warm','confident_error_pct'],100/3)
        self.assertEqual(by_method.loc['gap_route','corrected_pct'],50)
        self.assertTrue(pd.isna(by_method.loc['ft_weighted','confident_share_of_errors_pct']))
        warm['gap'][:] = 0
        self.assertTrue(s.confidence_tables(views)[0].corrected_pct.isna().all())

    def test_cache_and_repair(self):
        payload = b'fixture for cache integrity'
        with tempfile.TemporaryDirectory() as tmp, patch.object(s,'MNIST_SHA',hashlib.sha256(payload).hexdigest()), \
                patch('urllib.request.urlopen') as fetch, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            fetch.return_value = io.BytesIO(payload)
            path = s.mnist_path(root)
            self.assertEqual(path,root/'data'/'mnist.npz')
            self.assertEqual(path.read_bytes(),payload)
            self.assertEqual(s.mnist_path(root),path)
            fetch.assert_called_once_with(s.MNIST_URL,timeout=90)
            path.write_bytes(b'incomplete')
            fetch.return_value = io.BytesIO(b'invalid download')
            with self.assertRaises(ValueError):
                s.mnist_path(root)
            self.assertEqual(path.read_bytes(),b'incomplete')
            fetch.return_value = io.BytesIO(payload)
            self.assertEqual(s.mnist_path(root).read_bytes(),payload)
            self.assertEqual(next(path.parent.glob('mnist.invalid-*.npz')).read_bytes(),b'incomplete')

    def test_drive_and_checkout_match(self):
        # Mock only the Drive boundary so the real folder-creation code runs.
        with tempfile.TemporaryDirectory() as tmp:
            drive_root = Path(tmp)/'MyDrive'
            drive_root.mkdir()
            colab = types.ModuleType('google.colab')
            colab.drive = types.SimpleNamespace(mount=lambda path: None)
            with patch.dict(sys.modules,{'google.colab':colab}), patch.object(s,'Path',return_value=drive_root):
                root = s.mount_project()
            self.assertEqual(root,drive_root/'DL_Project3')
            local = Path(__file__).resolve().parents[1]/'result'
            created = {p.relative_to(root/'result') for p in (root/'result').rglob('*') if p.is_dir()}
            for study in s.STUDIES:
                for sub in s.result_dirs(study):
                    self.assertIn(Path(study)/sub,created)
            # The release contains completed runs only. Smoke and unused test folders
            # are created on Drive when needed and have no files in Git.
            expected = {Path(slug)/'full'/'validation' for slug in s.STUDIES}
            expected |= {Path(s.STUDIES[i])/'full'/'test' for i in (0, 1, 2, 3, 7)}
            self.assertTrue(expected <= created)
            self.assertTrue(all((local/p).is_dir() for p in expected))

    def test_splits_counts_and_pairs(self):
        train, val = s.indices(np.repeat(np.arange(10),6000))
        self.assertEqual((train.size,val.size),(48000,4000))
        self.assertFalse(np.intersect1d(train,val).size)
        for mode,n in [('full',4800),('smoke',1200)]:
            y = torch.arange(10).repeat_interleave(n)
            masks = {}
            unique = set()
            for i in range(1,8):
                rows = []
                for r in s.plan(i,mode):
                    unique.add(r)
                    palette, colors, counts = s.assignment(y,r)
                    mask = colors != y
                    reference = masks.setdefault((r.p,r.seed),mask)
                    self.assertTrue(torch.equal(mask,reference))
                    self.assertEqual(int(mask.sum()),round(r.p*len(y)/100))
                    if r.k in s.KS:
                        self.assertTrue((counts[0,1:r.k+1] == mask.sum()//(10*r.k)).all())
                        self.assertFalse(counts[0,7:].any())
                    if r.method == 'weighted':
                        w = s.loss_weights(mask,r.method)
                        self.assertAlmostEqual(w[mask].sum().item()/len(y),0.5,places=5)
                    rows.append(dict(**s.asdict(r),probe=0.,flip=0.,aligned=0.,all_colors=0.))
                pairs = s.contrasts(pd.DataFrame(rows),i)
                self.assertFalse(pairs.empty)
                expected_n = np.where(pairs.comparison.eq('5% K6 minus K1') & (i == 3), 10, 3)
                self.assertTrue((pairs.n == (1 if mode=='smoke' else expected_n)).all())
                if mode == 'full' and i == 4:
                    self.assertEqual(len(unique),102)
            for (p,seed),mask in masks.items():
                for (q,t),larger in masks.items():
                    if t==seed and p<q:
                        self.assertFalse((mask & ~larger).any())
            self.assertEqual(len(unique),17 if mode=='smoke' else 171)
            self.assertEqual(sum(r.epochs(mode) for r in unique),17 if mode=='smoke' else 2832)

    def test_primary_seeds_and_intervals(self):
        runs = s.plan(3,'full')
        reused = set(runs) & set(s.plan(2,'full'))
        self.assertEqual((len(runs),len(reused)),(75,18))
        self.assertEqual({r for r in runs if r.seed >= 3},
                         {s.Run(5,k,i) for k in (1,3,6) for i in range(3,10)})
        self.assertTrue(all(r.owner == (2 if r in reused else 3) for r in runs))
        self.assertEqual(len(s.plan(3,'smoke')),3)
        root = Path(__file__).resolve().parents[1]
        for r in reused:
            self.assertTrue(s.check_config(root,'full',r).is_file())
        for i in (1,2,4,5,6,7):
            self.assertEqual({r.seed for r in s.plan(i,'full')},{0,1,2})
        frame = pd.DataFrame([dict(**s.asdict(r),probe=(20+r.seed if r.k==6 else 20))
                              for r in reversed(runs)])
        pairs = s.contrasts(frame,3).set_index('comparison')
        primary = pairs.loc['5% K6 minus K1']
        np.testing.assert_allclose([primary[f'seed_{i}'] for i in range(10)],np.arange(10))
        half = 2.26215716285 * np.std(np.arange(10),ddof=1)/np.sqrt(10)
        np.testing.assert_allclose([primary.ci95_low_pp,primary.ci95_high_pp],[4.5-half,4.5+half])
        cross = pairs.loc['1% K6 minus 5% K1']
        self.assertEqual((cross.n,cross.mean_pp),(3,1))
        smoke = s.contrasts(frame[(frame.p==5)&(frame.seed==0)],3)
        self.assertTrue(smoke[['ci95_low_pp','ci95_high_pp']].isna().all().all())

    def test_assignment_reproduces_saved_runs(self):
        # The shared allocation rule must leave every v1 run unchanged.
        root = Path(__file__).resolve().parents[1]
        y = torch.arange(10).repeat_interleave(4800)
        runs = list(dict.fromkeys(r for i in range(1,8) for r in s.plan(i,'full')))
        self.assertEqual(len(runs),171)
        for r in runs:
            with self.subTest(run=r.key):
                palette, colors, table = s.assignment(y,r)
                folder = r.folder(root,'full')
                saved = pd.read_csv(folder/'pair_counts.csv').drop(columns='digit').to_numpy()
                self.assertTrue(np.array_equal(table.numpy(),saved))
                runtime = s.read_json(folder/'runtime.json')
                self.assertTrue(np.array_equal(np.float32(runtime['palette']),palette.numpy()))
                self.assertEqual(s.read_json(folder/'config.json'),s.experiment_config(r,'full'))
                self.assertEqual(r.alternatives,tuple(range(1,r.k+1)))

    def test_placement_design(self):
        self.assertEqual(s.STUDIES[8],'09_placement')
        self.assertEqual(s.result_dirs('09_placement'),('smoke/validation','full/validation'))
        base = 0.5 + 0.46*np.cos(2*np.pi*(np.arange(10)[:,None]/10 + np.arange(3)[None,:]/3))
        for mode,n in [('full',4800),('smoke',1200)]:
            runs = s.plan(9,mode)
            seeds = s.RING_SEEDS if mode == 'full' else s.RING_SEEDS[:1]
            self.assertEqual(len(runs),4*len(seeds))
            self.assertEqual(len({r.key for r in runs}),len(runs))
            # C and D lead the plan, and the fallback keeps exactly those pairs.
            self.assertEqual({r.arm for r in runs[:2*len(seeds)]},{'C','D'})
            self.assertEqual(s.plan(9,mode,arms='CD'),runs[:2*len(seeds)])
            self.assertTrue(all(r.owner == 9 and r.version == s.PLACEMENT_VERSION and r.epochs(mode) == (20 if mode == 'full' else 1)
                                for r in runs))
            y = torch.arange(10).repeat_interleave(n)
            m = round(n*0.05)
            for seed in seeds:
                arms = {r.arm: s.assignment(y,r) for r in runs if r.seed == seed}
                masks = {a: colors != y for a,(_,colors,_) in arms.items()}
                # Same counterexample images in every arm, and the same ones as v1 at this seed.
                reference = s.assignment(y,s.Run(5,6,seed))[1] != y
                self.assertTrue(all(torch.equal(mask,reference) for mask in masks.values()))
                step = 1 if seed % 2 == 0 else -1
                order = (seed - 10 + step*np.arange(10)) % 10
                for a,(palette,colors,table) in arms.items():
                    self.assertTrue(np.array_equal(palette.numpy(),np.float32(base[order])))
                    offsets = np.take_along_axis(table.numpy(),(np.arange(10)[:,None]+np.arange(10))%10,axis=1)
                    expected = np.array((n-m,)+tuple(c*m//6 for c in s.RING_ARMS[a])+(0,0,0))
                    self.assertTrue((offsets == expected).all())
                    self.assertTrue((table.sum(0) == n).all() and (table.sum(1) == n).all())
                shift = lambda colors: (colors - y) % 10
                near = torch.isin(shift(arms['D'][1]),torch.tensor([0,1,5,6]))
                self.assertTrue(torch.equal(arms['C'][1][near],arms['D'][1][near]))
                self.assertFalse(torch.isin(shift(arms['C'][1]),torch.tensor([2,4,7,8,9])).any())
                # Ring order: RGB distance from offset 8 grows with ring steps for every digit.
                palette = arms['D'][0].numpy().astype(np.float64)
                dist = np.linalg.norm(palette[:,None]-palette[None,:],axis=2)
                steps = [min(abs(o-8),10-abs(o-8)) for o in range(10)]
                for d in range(10):
                    row = [dist[(d+8)%10,(d+o)%10] for o in range(10)]
                    checked = 0
                    for a_ in range(10):
                        for b_ in range(10):
                            if steps[a_] < steps[b_]:
                                self.assertLess(row[a_],row[b_]-1e-6)
                                checked += 1
                    self.assertEqual(checked,41)
            self.assertEqual(len({tuple(s.assignment(y,r)[0].numpy().ravel()) for r in runs if r.arm == 'D'}),len(seeds))
        # Seen offsets come from positive counts, not a 1..K prefix.
        self.assertEqual(s.ring_run('B',10).alternatives,(6,))
        self.assertEqual(s.ring_run('C',11).alternatives,(1,3,5,6))
        geom = s.probe_geometry(s.assignment(torch.arange(10).repeat_interleave(1200),s.ring_run('C',10))[0],(1,3,5,6))
        # By design the arc center has no adjacent training color; offsets 7 and 9 touch +6 and the aligned color.
        self.assertEqual(geom.adjacent.tolist(),[o != 8 for o in geom.offset])
        # A model that reads the color is right only at offset +6, so a 1..K prefix would score 0.
        x = torch.ones(20,1,28,28)
        y = torch.arange(10).repeat(2)
        palette = torch.arange(10,dtype=torch.float32)[:,None].expand(10,3)
        class ColorReader(torch.nn.Module):
            def forward(self, batch):
                return F.one_hot((batch[:,0,0,0].round().long() - 6) % 10, 10).float()
        metrics, details = s.measure(ColorReader(),x,y,palette,(1,3,5,6))
        self.assertTrue(np.array_equal(details['by_digit_offset'].mean(0),np.where(np.arange(10) == 6,100.,0.)))
        self.assertAlmostEqual(metrics['seen_alt'],25.0)
        self.assertAlmostEqual(s.measure(ColorReader(),x,y,palette,(6,))[0]['seen_alt'],100.0)
        with tempfile.TemporaryDirectory() as tmp:
            r = s.ring_run('C',12)
            s.save_json(r.folder(Path(tmp),'full')/'config.json',s.experiment_config(r,'full'))
            self.assertTrue(s.check_config(Path(tmp),'full',r).is_file())
            config = s.read_json(r.folder(Path(tmp),'full')/'config.json')
            self.assertEqual((config['version'],config['run']['palette_order'],config['run']['counts']),('v2','ring',[1,0,3,0,1,1]))
        # Reports run end to end and survive a CSV round trip.
        rng = np.random.default_rng(0)
        truth = np.repeat(np.arange(10),4).astype(np.int8)
        views, rows = {}, []
        for r in s.plan(9,'full'):
            pred = np.where(rng.random((10,40)) < 0.5, truth[None,:], rng.integers(0,10,(10,40))).astype(np.int8)
            if r.arm == 'D':
                pred[8] = truth  # D is perfect at the center.
            cell = np.stack([(pred[:,truth == d] == d).mean(1) for d in range(10)])*100
            views[r] = dict(pred=pred,truth=truth,gap=np.zeros((10,40)),palette=np.zeros((10,3)),by_digit_offset=cell)
            rows.append(dict(**s.asdict(r),**r.labels,id=r.key,probe=cell[:,7:].mean(),aligned=cell[:,0].mean(),
                             flip=float(r.seed),all_colors=cell.mean()))
        frame = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.object(s,'display'), \
                patch.object(s.plt,'show'):
            frame.to_csv(Path(tmp)/'runs.csv',index=False)
            reloaded = pd.read_csv(Path(tmp)/'runs.csv')
            pd.testing.assert_frame_equal(s.contrasts(frame,9),s.contrasts(reloaded,9))
            self.assertEqual(len(s.contrasts(reloaded,9)),12)
            s.chart(reloaded,9,Path(tmp),'validation')
            scores, pairs = s.placement_report(reloaded,views,Path(tmp),'validation')
            self.assertTrue((Path(tmp)/'placement.png').is_file() and (Path(tmp)/'comparison.png').is_file())
        center = pairs.set_index(['comparison','metric']).loc[('D minus C','center')]
        expected = 100 - scores[scores.arm == 'C'].set_index('seed').center
        self.assertEqual(center.n,10)
        self.assertAlmostEqual(center.mean_pp,expected.mean())
        self.assertTrue(center.ci95_low_pp < center.mean_pp < center.ci95_high_pp)
        self.assertEqual(set(pairs.comparison),{'D minus C','B minus A','D minus B'})
        cd = [r for r in views if r.arm in 'CD']
        _, fallback = s.placement_tables(frame[frame.arm.isin(['C','D'])],{r: views[r] for r in cd})
        self.assertEqual(set(fallback.comparison),{'D minus C'})
        # recorded() and summarize() keep the four arms apart, including A and B with k = 1.
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.object(s,'display'), \
                patch.object(s.plt,'show'):
            root = Path(tmp)
            for r in s.plan(9,'full'):
                folder = r.folder(root,'full')
                s.save_json(folder/'config.json',s.experiment_config(r,'full'))
                s.save_json(folder/'done.json',dict(probe=float(r.seed),aligned=99.,flip=1.,all_colors=50.,
                                                    shared_alt=0.,conflict=0.,worst_probe=0.,seen_alt=0.))
                for name in ('validation.npz','history.csv'):
                    (folder/name).touch()
                r.checkpoints(root,'full').mkdir(parents=True)
                (r.checkpoints(root,'full')/'final.pt').touch()
            (root/'result'/s.STUDIES[8]/'full'/'validation').mkdir(parents=True)
            scores, paired = s.summarize(root,'full',s.plan(9,'full'),9)
            self.assertEqual(sorted(scores.arm.unique()),['A','B','C','D'])
            summary = pd.read_csv(root/'result'/s.STUDIES[8]/'full'/'validation'/'summary.csv')
            self.assertEqual(sorted(summary.arm),['A','B','C','D'])
            self.assertEqual(len(paired),12)
        # No v2 run can reach the test split.
        ring = s.plan(9,'full')[:1]
        for call in (lambda: s.final_evaluation(None,'full',ring,None),
                     lambda: s.read_views(Path('.'),'full',ring,'test'),
                     lambda: s.recorded(Path('.'),'full',ring,'test'),
                     lambda: s.placement_report(frame,{},None,'test')):
            with self.assertRaises(ValueError):
                call()

    def test_probe_error_breakdown(self):
        # Exploratory validation numbers recorded in the original experiment plan before the test release.
        root = Path(__file__).resolve().parents[1]
        views = s.read_views(root,'full',[r for r in s.plan(3,'full') if r.p == 5],'validation')
        cells, runs, summary, transitions, sole = s.error_tables(views)
        table = summary.set_index('k')
        np.testing.assert_allclose(table.loc[[1,3,6],['correct_mean','owner_mean','other_mean','owner_share_mean']].round(2),
                                   [[31.76,35.06,33.18,51.32],[51.90,20.98,27.13,43.73],[70.33,14.15,15.52,48.43]])
        np.testing.assert_allclose(cells.correct+cells.owner+cells.other,100)
        self.assertEqual(runs.groupby('k').adjacent_cells.sum().tolist(),[136,220,296])
        rows = sole[sole.k == 6].set_index('neighbor')
        self.assertEqual(rows.loc[['aligned','alternative','either'],['cells','seeds']].values.tolist(),
                         [[18,9],[25,10],[43,10]])
        np.testing.assert_allclose(rows.loc[['aligned','alternative','either'],['correct_pp','owner_pp','other_pp']].round(2),
                                   [[24.52,-10.82,-13.70],[14.83,-13.41,-1.42],[17.68,-12.37,-5.31]])
        self.assertEqual(transitions[transitions.k == 6].cells.sum(),300)
        self.assertTrue(all(isinstance(o,int) for t in cells.neighbor_offsets for o in t))
        # Unequal digit counts: each digit-offset cell has equal weight, not each view.
        palette = views[s.Run(5,1,0)]['palette']
        truth = np.concatenate([np.zeros(90,int),np.arange(1,10).repeat(10)]).astype(np.int8)
        pred = np.tile(truth,(10,1))
        pred[7:,truth == 0] = 7  # Digit 0 is wrong at every probe offset.
        cell = np.stack([(pred[:,truth == d] == d).mean(1) for d in range(10)])*100
        fake = {s.Run(5,k,0): dict(pred=pred,truth=truth,gap=np.zeros(pred.shape),palette=palette,by_digit_offset=cell)
                for k in (1,6)}
        fake[s.Run(5,6,0)] = dict(fake[s.Run(5,6,0)],pred=np.tile(truth,(10,1)),
                                  by_digit_offset=np.full((10,10),100.0))
        _, synth, _, _, _ = s.error_tables(fake)
        k1 = synth.set_index('k').loc[1]
        self.assertAlmostEqual(k1.correct,90.0)  # One of ten digits fails, although 90 of 180 views do.
        self.assertTrue(np.isnan(synth.set_index('k').loc[6].owner_share))

    def test_device_and_launch_limits(self):
        with patch('torch.cuda.is_available',return_value=False), self.assertRaises(RuntimeError):
            s.require_gpu()
        with patch('torch.cuda.is_available',return_value=True), patch('torch.cuda.get_device_name') as name, \
                redirect_stdout(io.StringIO()):
            name.return_value = 'Tesla T4'
            with self.assertRaises(RuntimeError):
                s.require_gpu()
            for label in ('NVIDIA A100-SXM4-40GB','NVIDIA L4'):
                name.return_value = label
                self.assertEqual(s.require_gpu().type,'cuda')
        runs = s.plan(5,'smoke')
        with patch.object(s,'fit') as fit, patch.object(s,'completed',side_effect=lambda root,m,r:r==runs[0]), \
                redirect_stdout(io.StringIO()):
            self.assertFalse(s.execute(None,'smoke',runs,None,None,max_new=1))
            fit.assert_called_once_with(None,'smoke',runs[1],None,None)


if __name__ == '__main__':
    unittest.main(verbosity=2)
