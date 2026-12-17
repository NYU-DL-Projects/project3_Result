# %% setup
"""Colored MNIST study. Generated notebooks embed these functions for standalone use."""
import hashlib
import json
import math
import os
import platform
import sys
from IPython.display import display
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

STUDIES = ('01_baselines', '02_quantity', '03_diversity', '04_weighting',
           '05_grpo', '06_uncertainty', '07_architectures', '08_evaluation', '09_placement')
RESULT_DIRS = ('smoke/validation', 'full/validation', 'full/test')
VALIDATION_ONLY = ('09_placement',)  # Never scored on the official test.
RATES = (0.5, 1, 2, 5, 10, 20)
KS = (1, 3, 6)
SEEDS = (0, 1, 2)
BATCH, LR, DECAY = 256, 1e-3, 1e-4
BRANCH_LR, GROUP, CLIP, KL, GAP = 3e-4, 8, 0.2, 0.01, 0.10
MNIST_URL = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
MNIST_SHA = '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
SPLIT_SEED = 181
VERSION = 'v1'  # Change for any change to model, optimization or measurement.
PLACEMENT_VERSION = 'v2'  # Ring-ordered palette and fixed color placement in study 09. Validation only.
BRANCHES = ('ft_ce', 'ft_weighted', 'grpo', 'weighted_grpo', 'gap_route', 'random_route')


def mount_project():
    from google.colab import drive
    drive.mount('/content/drive')
    drive_root = Path('/content/drive/MyDrive')
    if not drive_root.is_dir():
        raise RuntimeError('Google Drive mount is missing. Reconnect and authorize Drive.')
    root = drive_root/'DL_Project3'
    for name in ('data', 'checkpoints', 'result', 'report'):
        (root/name).mkdir(parents=True, exist_ok=True)
    for study in STUDIES:
        for subfolder in result_dirs(study):
            (root/'result'/study/subfolder).mkdir(parents=True, exist_ok=True)
    return root


def result_dirs(study):
    return tuple(d for d in RESULT_DIRS if not (study in VALIDATION_ONLY and d.endswith('test')))


def refuse_test(runs, split):
    if split == 'test' and any(STUDIES[r.owner-1] in VALIDATION_ONLY for r in runs):
        raise ValueError('Study 09 is validation-only. Keep its runs out of the test release.')


def atomic(path, write):
    """Publish only finished files, including on interrupted downloads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            write(f)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_json(path, obj):
    payload = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode()
    atomic(path, lambda f: f.write(payload))


def save_csv(path, frame):
    atomic(path, lambda f: f.write(frame.to_csv(index=False).encode()))


def read_json(path):
    return json.loads(path.read_text())


def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError('Choose an L4 or A100 GPU in Colab. CPU and MPS training are disabled.')
    name = torch.cuda.get_device_name(0)
    if not any(t == 'L4' or t.startswith('A100') for t in name.upper().split()):
        raise RuntimeError(f'Detected {name}. Select an L4 or A100 in Colab.')
    print('CUDA device:', name)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device('cuda:0')


# %% design
PRIMARY_SEEDS = tuple(range(10))


@dataclass(frozen=True)
class Run:
    p: float
    k: int
    seed: int
    method: str = 'ce'
    model: str = 'prkan'

    version = VERSION
    palette_order = 'random'

    @property
    def slots(self):
        """Offset for each counterexample, chosen by its rank modulo len(slots)."""
        return tuple(range(1, self.k + 1))

    @property
    def alternatives(self):
        return tuple(sorted(set(self.slots)))

    @property
    def labels(self):
        """Extra columns that identify a condition in saved tables."""
        return {}

    @property
    def key(self):
        return f'p{self.p:g}_k{self.k}_{self.model}_{self.method}_s{self.seed}'

    @property
    def owner(self):
        if self.model != 'prkan':
            return 7
        if self.method in ('gap_route', 'random_route'):
            return 6
        if self.method == 'warm' or self.method in BRANCHES:
            return 5
        if self.method == 'weighted':
            return 4
        if self.k in (0, 9):
            return 1
        # The extra 5% controls belong to 03. Existing K = 1 files stay in 02.
        return 2 if self.k == 1 and self.seed in SEEDS else 3

    def folder(self, root, mode):
        return root/'result'/STUDIES[self.owner-1]/mode/self.key

    def checkpoints(self, root, mode):
        return root/'checkpoints'/STUDIES[self.owner-1]/mode/self.key

    def epochs(self, mode):
        if mode == 'smoke':
            return 1
        return 6 if self.owner in (5, 6) else 20

    def warm(self):
        return Run(self.p, self.k, self.seed, 'warm')


# Study 09 splits each digit's counterexamples into sixths over offsets 1–6.
# C moves D's offsets 2 and 4 to 3, so offsets 0, 1, 5 and 6 keep the same images in C and D.
RING_ARMS = {'A': (6, 0, 0, 0, 0, 0), 'B': (0, 0, 0, 0, 0, 6),
             'C': (1, 0, 3, 0, 1, 1), 'D': (1, 1, 1, 1, 1, 1)}
RING_ARM_OF = {counts: arm for arm, counts in RING_ARMS.items()}
RING_SEEDS = tuple(range(10, 20))


@dataclass(frozen=True)
class RingRun(Run):
    """Validation-only placement run. Adjacent palette indices are adjacent hues."""
    counts: tuple = ()
    palette_order: str = 'ring'

    version = PLACEMENT_VERSION

    def __post_init__(self):
        assert self.counts in RING_ARMS.values() and self.seed in RING_SEEDS and self.palette_order == 'ring'
        assert (self.k, self.method, self.model) == (sum(c > 0 for c in self.counts), 'ce', 'prkan')

    @property
    def slots(self):
        return tuple(offset for offset, c in enumerate(self.counts, 1) for _ in range(c))

    @property
    def arm(self):
        return RING_ARM_OF[self.counts]

    @property
    def labels(self):
        return {'arm': self.arm}

    @property
    def key(self):
        return f'p{self.p:g}_ring{"".join(map(str, self.counts))}_{self.model}_{self.method}_s{self.seed}'

    @property
    def owner(self):
        return 9


def ring_run(arm, seed, p=5):
    counts = RING_ARMS[arm]
    return RingRun(p, sum(c > 0 for c in counts), seed, counts=counts)


def plan(study, mode, seeds=None, arms='CDAB'):
    """Include every control needed from a clean start. Shared run IDs prevent double training."""
    assert mode in ('smoke', 'full') and study in (1, 2, 3, 4, 5, 6, 7, 9)
    tiny = mode == 'smoke'
    if study == 9:
        seeds = (seeds or RING_SEEDS)[:1] if tiny else (seeds or RING_SEEDS)
        # C and D come first. Pass arms='CD' for the 20-run matched fallback.
        assert set(arms) <= set(RING_ARMS) and {'C', 'D'} <= set(arms)
        return [ring_run(arm, seed) for group in ('CD', 'AB') for seed in seeds for arm in group if arm in arms]
    if seeds is None:
        seeds = PRIMARY_SEEDS if study == 3 and not tiny else SEEDS
    runs = []
    for seed in (seeds[:1] if tiny else seeds):
        rates = (5,) if tiny or (study == 3 and seed not in SEEDS) else RATES
        pairs = (5,) if tiny else (1, 5)
        if study == 1:
            runs.extend(Run(p,k,seed) for p,k in [(0,0), (1,9), (90,9)])
        elif study == 2:
            runs.append(Run(0,0,seed))
            runs.extend(Run(p,1,seed) for p in rates)
        elif study == 3:
            runs.extend(Run(p,k,seed) for p in rates for k in KS)
        elif study == 4:
            runs.extend(Run(p,k,seed,m) for p in pairs for k in ((6,) if tiny else KS)
                        for m in ('ce','weighted'))
        elif study in (5,6):
            for p in pairs:
                runs.append(Run(p,6,seed,'warm'))
                methods = BRANCHES[:4] if study == 5 else ('ft_weighted','weighted_grpo','gap_route','random_route')
                runs.extend(Run(p,6,seed,m) for m in methods)
        elif study == 7:
            runs.extend(Run(5,k,seed,'ce',a) for k in ((6,) if tiny else KS)
                        for a in ('prkan','mlp','cnn','vit'))
    return list(dict.fromkeys(runs))


def manifest(root, mode, runs):
    return pd.DataFrame([dict(**asdict(r), epochs=r.epochs(mode), id=r.key,
                              directory=STUDIES[r.owner-1],
                              saved=(r.folder(root,mode)/'done.json').exists()) for r in runs])


# %% data
def mnist_path(root):
    """Use the shared Drive cache. Preserve any unexpected file before replacing it."""
    path = root/'data'/'mnist.npz'
    previous = None
    if path.is_file():
        previous = path.read_bytes()
        digest = hashlib.sha256(previous).hexdigest()
        if digest == MNIST_SHA:
            print('Verified cached dataset:',path)
            return path
        print('Unexpected checksum. Acquiring a verified replacement for',path)
    else:
        print('Downloading MNIST to',path)
    with urllib.request.urlopen(MNIST_URL, timeout=90) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != MNIST_SHA:
        raise ValueError('MNIST download failed its SHA-256 check. Re-run the data cell.')
    if previous is not None:
        backup = path.with_name('mnist.invalid-'+digest[:12]+'.npz')
        atomic(backup,lambda f:f.write(previous))
        print('Preserved previous bytes at',backup)
    atomic(path,lambda f:f.write(payload))
    if hashlib.sha256(path.read_bytes()).hexdigest() != MNIST_SHA:
        raise IOError('Drive write verification failed. Reconnect Drive and re-run.')
    return path


def indices(labels):
    rng = np.random.default_rng(SPLIT_SEED)
    ids = np.stack([rng.permutation(np.flatnonzero(labels == digit))[:5200] for digit in range(10)])
    assert ids.shape == (10,5200) and np.unique(ids).size == 52000
    return ids[:,:4800], ids[:,4800:]


def load_data(root, mode):
    """Use only the training partition. Split handwriting before applying color."""
    with np.load(mnist_path(root), allow_pickle=False) as archive:
        x, y = archive['x_train'], archive['y_train']
    tr, va = indices(y)
    path = root/'data'/'split_181.npz'
    if not path.exists():
        atomic(path, lambda f: np.savez_compressed(f, train=tr, validation=va))
    with np.load(path, allow_pickle=False) as saved:
        if not (np.array_equal(tr, saved['train']) and np.array_equal(va, saved['validation'])):
            raise ValueError(f'Unexpected split file at {path}. Check its source before proceeding.')
    def select(ids):
        flat = ids.ravel()
        return (torch.from_numpy(x[flat]).float().reshape(-1,1,28,28)/255,
                torch.from_numpy(y[flat]).long())
    if mode == 'smoke':
        tr, va = tr[:,:1200], va[:,:40]
    return (*select(tr), *select(va))


def assignment(y, run):
    """Keep the counterexample IDs nested across p and identical across K for each seed."""
    n = len(y)//10
    assert torch.equal(y, torch.arange(10).repeat_interleave(n))
    rng = np.random.default_rng(501 + run.seed)
    angle = 2*np.pi*(np.arange(10)[:,None]/10 + np.arange(3)[None,:]/3)
    # Always draw the permutation so the image ranks below match for a given seed.
    order = rng.permutation(10)
    if run.palette_order == 'ring':
        step = 1 if run.seed % 2 == 0 else -1
        order = (run.seed - RING_SEEDS[0] + step*np.arange(10)) % 10
    palette = torch.tensor((0.5 + 0.46*np.cos(angle))[order], dtype=torch.float32)
    ranks = torch.from_numpy(np.stack([rng.permutation(n) for _ in range(10)]).ravel())
    m = round(n * run.p / 100)
    slots = run.slots
    assert math.isclose(m, n*run.p/100) and (m == 0) == (not slots) and m >= len(slots)
    shift = torch.where(ranks < m, torch.tensor(slots or (0,))[ranks % max(len(slots),1)], 0)
    colors = (y + shift) % 10
    table = torch.bincount(10*y + colors, minlength=100).reshape(10,10)
    assert (table.sum(0) == n).all() and (table.sum(1) == n).all()
    # Rows of by_offset are digits and columns are offsets. Unused offsets, including the probe, stay empty.
    by_offset = np.take_along_axis(table.numpy(), (np.arange(10)[:,None] + np.arange(10)) % 10, axis=1)
    expected = np.bincount(np.array(slots, dtype=int), minlength=10) * m / max(len(slots),1)
    expected[0] = n - m
    assert (np.abs(by_offset - expected) < 1).all()
    return palette, colors, table


def rgb(x, palette, colors):
    return x * palette[colors, :, None, None]


# %% models
class AttentionLayer(nn.Module):
    """PRKAN attention path, following Ta et al. (2025). Exact settings in docs/experiments.md."""
    def __init__(self, width, outputs):
        super().__init__()
        self.register_buffer('knots', torch.linspace(-1.5,1.5,8))
        self.score = nn.Linear(8,1)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width,outputs))

    def forward(self, x):
        basis = torch.exp(-((x.unsqueeze(-1)-self.knots)/(3/7)).square())
        weights = self.score(basis).squeeze(-1).softmax(1)
        return self.head(weights * basis.sum(-1))


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3,64,7,stride=7)
        self.pos = nn.Parameter(torch.randn(1,16,64)*0.02)
        self.blocks = nn.Sequential(*[nn.TransformerEncoderLayer(
            64,4,128,dropout=0.,activation='gelu',batch_first=True) for _ in range(4)])
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64,10))

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1,2)
        return self.head(self.blocks(tokens+self.pos).mean(1))


def make_model(name):
    if name == 'prkan':
        return nn.Sequential(nn.Flatten(), AttentionLayer(2352,64), AttentionLayer(64,10))
    if name == 'mlp':
        return nn.Sequential(nn.Flatten(), nn.Linear(2352,64), nn.ReLU(), nn.Linear(64,64),
                             nn.ReLU(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,10))
    if name == 'cnn':
        return nn.Sequential(nn.Conv2d(3,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(32*7*7,96), nn.ReLU(), nn.Linear(96,10))
    if name == 'vit':
        return TinyViT()
    raise ValueError(name)


# %% metrics
@torch.inference_mode()
def logits(net, x):
    net.eval()
    return torch.cat([net(batch) for batch in x.split(512)])


@torch.inference_mode()
def measure(net, x, y, palette, alternatives, reference=None):
    """One prediction per handwriting and offset. Macro averages give each digit equal weight."""
    scores = torch.stack([logits(net, rgb(x,palette,(y+j)%10)) for j in range(10)])
    assert torch.isfinite(scores).all()
    pred = scores.argmax(2).cpu().numpy()
    truth = y.cpu().numpy()
    correct = pred == truth[None,:]
    cell = np.stack([correct[:,truth == d].mean(1) for d in range(10)])
    flips = pred[7:] != pred[0]
    stats = {
        'aligned':cell[:,0].mean(), 'shared_alt':cell[:,1].mean(),
        'probe':cell[:,7:].mean(), 'worst_probe':cell[:,7:].min(),
        'all_colors':cell.mean(), 'conflict':cell[:,1:].mean(),
        'flip':np.mean([flips[:,truth == d].mean() for d in range(10)])
    }
    if alternatives:
        stats['seen_alt'] = cell[:,list(alternatives)].mean()
    if reference is not None:
        # This mask is for analysis only. The training gate uses training examples only.
        close = reference[7:] <= GAP
        if close.any():
            stats['close_probe'] = correct[7:][close].mean()
    metrics = {name:float(100*value) for name,value in stats.items()}
    if reference is not None:
        metrics['close_views'] = int(close.sum())
    top = scores.softmax(2).topk(2,dim=2).values
    gap = (top[:,:,0]-top[:,:,1]).cpu().numpy()
    details = dict(pred=pred.astype(np.int8), truth=truth.astype(np.int8),
                   gap=gap, by_digit_offset=100*cell, palette=palette.cpu().numpy())
    return metrics, details


def experiment_config(r, mode):
    # JSON stores tuples as lists, so compare saved configurations in that form.
    run = {name: list(v) if isinstance(v, tuple) else v for name, v in asdict(r).items()}
    return dict(version=r.version, mode=mode, run=run, epochs=r.epochs(mode),
                batch=BATCH, lr=BRANCH_LR if r.method in BRANCHES else LR, decay=DECAY,
                n_train=12000 if mode=='smoke' else 48000, split_seed=SPLIT_SEED,
                n_val=400 if mode=='smoke' else 4000, dataset_sha=MNIST_SHA,
                group=GROUP, clip=CLIP, kl=KL, gap=GAP, probe=[7,8,9])


def check_config(root, mode, r):
    dest = r.folder(root,mode)
    path = dest/'config.json'
    if path.exists() and read_json(path) != experiment_config(r,mode):
        raise ValueError(f'Configuration mismatch at {dest}. Use a new version or archive the old run first.')
    return path


def completed(root, mode, r):
    dest = r.folder(root,mode)
    mark = dest/'done.json'
    if not mark.exists():
        return False
    if not all(path.exists() for path in [
        check_config(root,mode,r), dest/'validation.npz', dest/'history.csv',
        r.checkpoints(root,mode)/'final.pt']):
        raise FileNotFoundError(f'Incomplete stored run {dest}. Check Drive sync before continuing.')
    return True


def restore(root, mode, r, device):
    if not completed(root,mode,r):
        raise FileNotFoundError(r.key)
    net = make_model(r.model)
    path = r.checkpoints(root,mode)/'final.pt'
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device).eval()


# %% rl
def make_route(log_ref, conflict, method, seed):
    """Fix each route before fine-tuning. Match the random gate by alignment stratum."""
    top = log_ref.exp().topk(2,dim=1).values
    gate = (top[:,0] - top[:,1] <= GAP).cpu()
    if method == 'random_route':
        gen = torch.Generator().manual_seed(31000+seed)
        randomized = torch.zeros_like(gate)
        for group in (conflict.cpu(), ~conflict.cpu()):
            ids = torch.where(group)[0]
            order = torch.randperm(len(ids),generator=gen)
            randomized[ids[order[:int(gate[ids].sum())]]] = True
            assert randomized[ids].sum() == gate[ids].sum()
        gate = randomized
    elif method != 'gap_route':
        gate[:] = True
    return gate.to(log_ref.device)


@torch.no_grad()
def rollout(net, x, y, generator):
    """Collect eight actions per image under one fixed behavior policy per block."""
    old = net(x).log_softmax(1)
    actions = torch.multinomial(old.exp(),GROUP,replacement=True,generator=generator)
    rewards = actions.eq(y[:,None]).float()
    sd = rewards.std(1,keepdim=True,unbiased=False)
    adv = (rewards-rewards.mean(1,keepdim=True))/(sd+1e-4)
    return actions, old.gather(1,actions), adv, sd[:,0].eq(0)


def policy_loss(z, ref, actions, old, adv):
    lp = z.log_softmax(1)
    ratio = (lp.gather(1,actions)-old).exp()
    term = torch.minimum(ratio*adv, ratio.clamp(1-CLIP,1+CLIP)*adv)
    kl = (lp.exp()*(lp-ref)).sum(1)
    return -term.mean(1) + KL*kl


# %% training
def loss_weights(conflict, method):
    if method not in ('weighted','ft_weighted','weighted_grpo','gap_route','random_route'):
        return torch.ones_like(conflict,dtype=torch.float32)
    f = conflict.float().mean()
    assert 0 < f < 1
    weights = torch.where(conflict, 0.5/f, 0.5/(1-f))
    assert torch.isclose(weights.mean(), weights.new_tensor(1.0), atol=1e-5)
    return weights


def train_epoch(net, opt, x, y, weights, conflict, order, policy):
    net.train()
    totals = torch.zeros(7,device=x.device)
    for ids in order.split(4*BATCH):
        # begin policy
        if policy is not None:
            ref, gate, rng = policy
            action, old, adv, equal = rollout(net,x[ids],y[ids],rng)
            totals[5] += (equal & gate[ids]).sum()
            totals[6] += gate[ids].sum()
        # end policy
        for start in range(0,len(ids),BATCH):
            j = slice(start,start+BATCH)
            ii = ids[j]
            opt.zero_grad(set_to_none=True)
            z = net(x[ii])
            ce = F.cross_entropy(z,y[ii],reduction='none')
            per_image = ce
            # begin policy
            if policy is not None:
                rl = policy_loss(z,ref[ii],action[j],old[j],adv[j])
                per_image = torch.where(gate[ii],rl,ce)
            # end policy
            loss = (weights[ii]*per_image).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                hit = z.argmax(1).eq(y[ii])
                totals[0] += loss.detach()*len(ii)
                totals[1] += (ce * ~conflict[ii]).sum()
                totals[2] += (ce * conflict[ii]).sum()
                totals[3] += (hit & ~conflict[ii]).sum()
                totals[4] += (hit & conflict[ii]).sum()
    if not torch.isfinite(totals).all():
        raise FloatingPointError('Non-finite training statistics. Check the last checkpoint.')
    obj, la, lc, ha, hc, ties, routed = totals.tolist()
    nc = int(conflict.sum())
    na = len(y)-nc
    row = dict(train_objective=obj/len(y), train_aligned_ce=la/na, train_aligned=100*ha/na)
    if nc:
        row.update(train_conflict_ce=lc/nc, train_conflict=100*hc/nc)
    # begin policy
    if policy is not None:
        row['routed_pct'] = 100*routed/len(y)
        if routed:
            row['equal_rewards_pct'] = 100*ties/routed
    # end policy
    return row


def fit(root, mode, r, data, device):
    """Resume at the last saved epoch. Commit done.json only after all artifacts exist."""
    if device.type != 'cuda':
        raise RuntimeError('This study trains on CUDA only.')
    config_file = check_config(root,mode,r)
    if completed(root,mode,r):
        print('Reusing',r.key)
        return
    spec = experiment_config(r,mode)
    dest = r.folder(root,mode)
    ck = r.checkpoints(root,mode)
    print('Training',r.key,flush=True)
    save_json(config_file,spec)
    tx,ty,vx,vy = data
    palette, colors, table = assignment(ty,r)
    save_csv(dest/'pair_counts.csv',pd.DataFrame(table.numpy(),columns=[f'color_{i}' for i in range(10)]).rename_axis('digit').reset_index())
    npal = palette.numpy().tolist()
    palette, colors = palette.to(device), colors.to(device)
    y, vx, vy = ty.to(device), vx.to(device), vy.to(device)
    x = rgb(tx.to(device),palette,colors)
    conflict = colors != y
    weights = loss_weights(conflict,r.method)
    torch.manual_seed(9000+r.seed)
    net = make_model(r.model).to(device)
    policy, reference = None, None
    # begin policy
    if r.method in BRANCHES:
        net = restore(root,mode,r.warm(),device)
        with np.load(r.warm().folder(root,mode)/'validation.npz',allow_pickle=False) as pre:
            reference = pre['gap']
        if r.method in ('grpo','weighted_grpo','gap_route','random_route'):
            ref = logits(net,x).log_softmax(1)
            gate = make_route(ref,conflict,r.method,r.seed)
            policy = (ref,gate,torch.Generator(device=device))
    # end policy
    runtime = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                   cuda=torch.version.cuda, numpy=np.__version__, python=platform.python_version(),
                   params=sum(p.numel() for p in net.parameters()), palette=npal,
                   updates_per_epoch=math.ceil(len(y)/BATCH))
    save_json(dest/'runtime.json',runtime)
    opt = torch.optim.AdamW(net.parameters(),lr=spec['lr'],weight_decay=DECAY)
    resume = ck/'resume.pt'
    history = []
    if resume.exists():
        state = torch.load(resume,map_location='cpu',weights_only=True)
        assert state['spec'] == spec
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history = state['history']
        print('Restored',len(history),'epochs')
    count = spec['epochs']
    for epoch in range(len(history)+1,count+1):
        total_epoch = epoch+(r.warm().epochs(mode) if r.method in BRANCHES else 0)
        gen = torch.Generator().manual_seed(60000+100*r.seed+total_epoch)
        order = torch.randperm(len(y),generator=gen).to(device)
        # begin policy
        if policy is not None:
            policy[2].manual_seed(80000+100*r.seed+total_epoch)
        # end policy
        torch.cuda.synchronize()
        start = time.perf_counter()
        row = train_epoch(net,opt,x,y,weights,conflict,order,policy)
        torch.cuda.synchronize()
        row.update(epoch=epoch, total_epoch=total_epoch, train_s=time.perf_counter()-start)
        checkpoint = epoch in (1,5,10,15,count)
        if checkpoint:
            metrics, details = measure(net,vx,vy,palette,r.alternatives,reference)
            row.update(metrics)
        row['elapsed_s'] = time.perf_counter()-start
        history.append(row)
        print(f"  {epoch}/{count}  {row['train_s']:.2f} s train",
              f"  validation probe {row['probe']:.2f}%" if checkpoint else '',flush=True)
        if checkpoint:
            save_csv(dest/'history.csv',pd.DataFrame(history))
            if epoch < count:
                state = dict(model=net.state_dict(),optimizer=opt.state_dict(),spec=spec,history=history)
                atomic(resume,lambda f:torch.save(state,f))
                atomic(ck/f'epoch_{epoch:02d}.pt',lambda f:torch.save(net.state_dict(),f))
        if row['train_s'] >= 7200:
            raise RuntimeError('Two-hour epoch limit reached. Stop and review the run.')
    atomic(ck/'final.pt',lambda f:torch.save(net.state_dict(),f))
    atomic(dest/'validation.npz',lambda f:np.savez_compressed(f,**details))
    save_json(dest/'done.json',dict(**metrics,train_seconds=sum(e['train_s'] for e in history),
                                   measured_seconds=sum(e['elapsed_s'] for e in history)))
    resume.unlink(missing_ok=True)


def execute(root, mode, runs, device, data, max_new=None):
    """Finish at most max_new pending runs, counting each shared warm-up once."""
    pending = [r for r in runs if not completed(root,mode,r)]
    if max_new is not None:
        assert isinstance(max_new,int) and max_new > 0
    selected = pending[:max_new]
    print(f'{len(runs)-len(pending)} saved, {len(selected)} to run now.')
    for i,r in enumerate(selected,1):
        print(f'[{i}/{len(selected)}]',end=' ')
        fit(root,mode,r,data,device)
    remaining = len(pending)-len(selected)
    if remaining:
        print(f'{remaining} runs left. Re-run the launch cell to continue. Summaries wait for completion.')
    return remaining == 0


# %% reporting
def recorded(root,mode,runs,split):
    refuse_test(runs, split)
    rows = []
    for r in runs:
        if not completed(root,mode,r):
            raise FileNotFoundError(f'Finish {r.key} before analysis.')
        path = r.folder(root,mode)
        val = read_json(path/'done.json')
        if split == 'test':
            val = read_json(path/'test.json')
        rows.append(dict(**asdict(r),**r.labels,id=r.key,split=split,
                         probe_unseen=r.k<9, **val))
    return pd.DataFrame(rows)


def contrasts(frame,study):
    """Paired percentage point differences. Each row compares the same replicate seeds."""
    pairs = []
    def compare(label,a,b):
        left,right = a.set_index('seed'),b.set_index('seed')
        if left.empty or right.empty:
            return
        assert left.index.is_unique and right.index.is_unique
        assert set(left.index) == set(right.index)
        for metric in ('probe','aligned','flip','all_colors','close_probe'):
            if metric not in frame:
                continue
            delta = (left[metric]-right[metric]).dropna()
            if delta.empty:
                continue
            pairs.append(dict(comparison=label,metric=metric,mean_pp=delta.mean(),
                              sd_pp=delta.std(),n=len(delta),
                              **{f'seed_{s}':v for s,v in delta.items()}))
    f = frame
    if study == 1:
        compare('independent minus 99% aligned',f[f.p==90],f[f.p==1])
    elif study == 2:
        for p in sorted(f.p.unique()):
            if p:
                compare(f'{p:g}% minus 0%',f[f.p==p],f[f.p==0])
    elif study == 3:
        for p,g in f.groupby('p'):
            compare(f'{p:g}% K6 minus K1',g[g.k==6],g[g.k==1])
        # Only the three original seeds exist at both rates.
        shared = f[f.seed.isin(SEEDS)]
        for q in (5,10):
            compare(f'1% K6 minus {q}% K1',shared[(shared.p==1)&(shared.k==6)],
                    shared[(shared.p==q)&(shared.k==1)])
    elif study == 4:
        for (p,k),g in f.groupby(['p','k']):
            compare(f'{p:g}% K{k} weighted minus CE',g[g.method=='weighted'],g[g.method=='ce'])
    elif study == 9:
        for a,b in (('D','C'),('B','A'),('D','B')):
            compare(f'{a} minus {b}',f[f.arm==a],f[f.arm==b])
    elif study in (5,6):
        targets = [('grpo','ft_ce'),('weighted_grpo','ft_weighted'),('ft_weighted','ft_ce')] if study==5 else [
            ('gap_route','random_route'), ('gap_route','ft_weighted'), ('gap_route','weighted_grpo')]
        for p,g in f.groupby('p'):
            for a,b in targets:
                compare(f'{p:g}% {a} minus {b}',g[g.method==a],g[g.method==b])
    else:
        for k,g in f.groupby('k'):
            for name in ('mlp','cnn','vit'):
                compare(f'K{k} {name} minus PRKAN',g[g.model==name],g[g.model=='prkan'])
    results = pd.DataFrame(pairs)
    if study in (3, 9) and len(results):
        add_intervals(results)
    return results


def add_intervals(results):
    """Two-sided 95% Student t intervals across paired seed differences, in percentage points."""
    from scipy.stats import t
    valid = results.n > 1
    df = results.loc[valid, 'n'] - 1
    half = t.ppf(0.975, df) * results.loc[valid, 'sd_pp'] / np.sqrt(df + 1)
    results['ci95_low_pp'] = results.mean_pp - half
    results['ci95_high_pp'] = results.mean_pp + half
    return results


def primary_report(frame, pairs, where, mode, split):
    """Summarize the prespecified probe comparison at 5% with paired seeds."""
    scores = frame[frame.p == 5].pivot(index='seed', columns='k', values='probe')
    expected = PRIMARY_SEEDS if mode == 'full' else SEEDS[:1]
    if (set(scores.index) != set(expected) or set(scores.columns) != set(KS)
            or not np.isfinite(scores.to_numpy()).all()):
        raise ValueError('Incomplete 5% seed block. Finish every K before reporting.')
    scores = scores.loc[list(expected), list(KS)].rename(columns=lambda k: f'K{k}_pct')
    scores['K6_minus_K1_pp'] = scores.K6_pct - scores.K1_pct
    stat = pairs[(pairs.comparison == '5% K6 minus K1') & (pairs.metric == 'probe')].iloc[0]
    assert stat.n == len(scores) and np.isclose(scores.K6_minus_K1_pp.mean(), stat.mean_pp)
    save_csv(where/'primary_pairs.csv', scores.reset_index())
    print('5% counterexamples · probe accuracy by seed')
    display(scores.round(3))
    title = f'K = 6 minus K = 1   {stat.mean_pp:+.2f} pp'
    if stat.n > 1:
        title += f'   ·   95% CI [{stat.ci95_low_pp:.2f}, {stat.ci95_high_pp:.2f}]'
    print(title)
    fig, ax = plt.subplots(figsize=(8, 3.7), layout='constrained')
    delta = scores.K6_minus_K1_pp
    if stat.n > 1:
        ax.axhspan(stat.ci95_low_pp, stat.ci95_high_pp, color='#00766f', alpha=.14,
                   label='95% CI for mean')
    ax.axhline(0, color='#7a8390', linewidth=.9)
    ax.axhline(stat.mean_pp, color='#00766f', label='Paired mean')
    ax.scatter(scores.index, delta, color='#293c78', s=45, zorder=3, label='Seed')
    ax.set_xticks(scores.index)
    ax.set(title=title, xlabel=f'Seed · {split} · 5% counterexamples',
           ylabel='Change in probe accuracy (pp)')
    ax.legend(loc='center left', bbox_to_anchor=(1.01,.5), frameon=False)
    fig.savefig(where/'primary_pairs.png', dpi=170, bbox_inches='tight')
    plt.show()
    plt.close(fig)


ARM_COLORS = ('#00766f', '#c04f28', '#3952a0', '#976392')
BARS = {1: ('p', (0, 1, 90), ('100% aligned', '99% aligned', 'Independent'), 'Training condition'),
        9: ('arm', tuple('ABCD'), ('A · all at +1', 'B · all at +6', 'C · far ones at +3', 'D · spread'),
            'Placement of 240 counterexamples per digit')}


def chart(frame, study, where, split):
    f = frame.copy()
    fig,axes = plt.subplots(1,2,figsize=(11.6,4.2),layout='constrained')
    colors = [*ARM_COLORS,'#857125']
    score = ('all_colors','Accuracy across all colors') if study == 1 else ('probe','Accuracy on offsets 7–9')
    for ax,(metric,title) in zip(axes,[score,('flip','Prediction changes after recoloring')]):
        if study in BARS:
            column, order, names, xlabel = BARS[study]
            means = f.groupby(column)[metric].mean().reindex(order)
            err = f.groupby(column)[metric].std().reindex(order).fillna(0)
            keep = means.notna().to_numpy()
            ax.bar(np.array(names)[keep],means[keep],color=np.array(colors[:len(order)])[keep],
                   yerr=err[keep],capsize=3)
            ax.set_xlabel(xlabel)
            ax.tick_params(axis='x',labelsize=8)
        else:
            if study==4:
                f['series'] = f.method+' · '+f.p.astype(str)+'%'
            group = {2:'model',3:'k',4:'series',5:'method',6:'method',7:'model'}[study]
            xx = 'k' if study in (4,7) else 'p'
            for i,(name,g) in enumerate(f.groupby(group)):
                values = g.groupby(xx)[metric].agg(['mean','std'])
                tag = f'K = {name}' if study==3 else str(name)
                ax.errorbar(range(len(values)),values['mean'],yerr=values['std'].fillna(0),
                            marker='o',capsize=3,label=tag,color=colors[i%len(colors)],
                            ls='--' if i >= len(colors) else '-')
            labels = sorted(f[xx].unique())
            ax.set_xticks(range(len(labels)),[f'{v:g}' for v in labels])
            ax.set_xlabel('Alternative colors per digit' if xx=='k' else 'Counterexamples (%)')
        ax.set_title(title,loc='left')
        ax.set_ylabel('Percent')
        ax.set_ylim(-4,105)
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    if study not in BARS:
        axes[1].legend(loc='upper left',bbox_to_anchor=(1.02,1),frameon=False,fontsize=8)
    note = '10 seeds at 5%, 3 elsewhere' if study == 3 and f.seed.nunique() == 10 else 'when available'
    fig.suptitle(f'{STUDIES[study-1]}  ·  {split}  ·  mean ± seed SD ({note})')
    fig.savefig(where/'comparison.png',dpi=170,bbox_inches='tight')
    plt.show()
    plt.close(fig)


def summarize(root,mode,runs,study,split='validation'):
    frame = recorded(root,mode,runs,split)
    where = root/'result'/STUDIES[study-1]/mode/split
    metrics = ['aligned','probe','flip','all_colors','shared_alt','conflict','worst_probe','seen_alt']
    metrics += [m for m in ('close_probe','train_seconds') if m in frame]
    design = ['model','method','p','k','probe_unseen'] + [c for c in ('arm',) if c in frame]
    grouped = frame.groupby(design)[metrics].agg(['mean','std','count'])
    grouped.columns = ['_'.join(x) for x in grouped.columns]
    save_csv(where/'runs.csv',frame)
    save_csv(where/'summary.csv',grouped.reset_index())
    pairs = contrasts(frame,study)
    save_csv(where/'paired.csv',pairs)
    chart(frame,study,where,split)
    if study == 3:
        primary_report(frame, pairs, where, mode, split)
    print('Saved',where)
    return frame,pairs


def show_diagnostics(root,mode,r,split,gray):
    """Illustrate the first available failures in source order. Show all ten colors."""
    dest = r.folder(root,mode)
    with np.load(dest/f'{split}.npz',allow_pickle=False) as saved:
        y, pred, matrix, palette = (saved[n] for n in ('truth','pred','by_digit_offset','palette'))
    assert len(gray) == len(y)
    colors = (np.arange(10)[None,:]+np.arange(10)[:,None])%10
    heat = np.empty_like(matrix)
    np.put_along_axis(heat,colors,matrix,axis=1)
    fig,ax = plt.subplots(figsize=(7,5.3),layout='constrained')
    im = ax.imshow(heat,cmap='viridis',vmin=0,vmax=100)
    for digit in range(10):
        for j in range(10):
            value = heat[digit,j]
            ax.text(j,digit,f'{value:.0f}',ha='center',va='center',fontsize=8,
                    color='white' if value<50 else 'black')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set(xlabel='Palette index',ylabel='True digit',title=f'{split} accuracy (%) · {r.key}')
    fig.colorbar(im,ax=ax,shrink=.8)
    fig.savefig(dest/f'{split}_heatmap.png',dpi=160)
    plt.show()
    plt.close(fig)
    bad = (pred[0] == y) & (pred[7:] != y).any(0)
    ids = [np.flatnonzero(bad & (y==d))[0] for d in range(10) if (bad & (y==d)).any()][:4]
    if not ids:
        print('No aligned-correct / probe-wrong example for',r.key)
        return
    fig,axes = plt.subplots(len(ids),10,figsize=(13,1.6*len(ids)+.4),squeeze=False,layout='constrained')
    for row,i in enumerate(ids):
        for shift,ax in enumerate(axes[row]):
            pic = gray[i].reshape(28,28,1)*palette[(int(y[i])+shift)%10]
            ax.imshow(pic)
            ax.set_xticks([])
            ax.set_yticks([])
            if not shift:
                ax.set_ylabel(f'True {y[i]}')
            ax.set_title(f'+{shift} → {pred[shift,i]}',fontsize=9,
                         color='#00766f' if pred[shift,i]==y[i] else '#b12718')
    fig.suptitle('Fixed handwriting · color offset → predicted digit')
    fig.savefig(dest/f'{split}_failures.png',dpi=160)
    plt.show()
    plt.close(fig)


def learning_curve(root,mode,r):
    path = r.folder(root,mode)
    h = pd.read_csv(path/'history.csv')
    fig,ax = plt.subplots(figsize=(7,3.3),layout='constrained')
    for name,label,color in [('aligned','Dominant color','#00766f'),('probe','Offsets 7–9','#bd4e2d'),
                             ('flip','Flip rate','#47569b')]:
        g = h.dropna(subset=[name])
        ax.plot(g.total_epoch,g[name],marker='o',color=color,label=label)
    ax.set(title=f'Validation · {r.key}',xlabel='Total training epochs',ylabel='Percent',ylim=(-3,103))
    ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),frameon=False)
    ax.grid(axis='y',alpha=.2)
    fig.savefig(path/'learning.png',dpi=160)
    plt.show()
    plt.close(fig)


# %% testing
def final_evaluation(root,mode,runs,device):
    """Read the official test split only after an explicit request in notebook 08."""
    refuse_test(runs, 'test')
    if mode != 'full' or device.type != 'cuda':
        raise RuntimeError('Official evaluation requires full GPU runs.')
    missing = [r.key for r in runs if not completed(root,mode,r)]
    if missing:
        raise RuntimeError(f'Missing final checkpoints: {missing}')
    with np.load(mnist_path(root),allow_pickle=False) as ar:
        x = torch.from_numpy(ar['x_test']).float().reshape(-1,1,28,28)/255
        y = torch.from_numpy(ar['y_test']).long()
    assert len(x)==len(y)==10000
    pixels = x.numpy()
    x,y = x.to(device),y.to(device)
    for r in runs:
        path = r.folder(root,mode)
        if (path/'test.json').is_file() and (path/'test.npz').is_file():
            continue
        net = restore(root,mode,r,device)
        palette = torch.tensor(read_json(path/'runtime.json')['palette'],device=device)
        reference = None
        if r.method in BRANCHES:
            with np.load(r.warm().folder(root,mode)/'test.npz',allow_pickle=False) as ar:
                reference = ar['gap']
        metrics, details = measure(net,x,y,palette,r.alternatives,reference)
        atomic(path/'test.npz',lambda f:np.savez_compressed(f,**details))
        save_json(path/'test.json',metrics)
    return pixels


# %% predictions
def read_views(root, mode, runs, split):
    """Read frozen predictions once. Axis 0 is the color offset, axis 1 is handwriting."""
    if split not in ('validation', 'test') or (split == 'test' and mode != 'full'):
        raise ValueError('Invalid evaluation split or mode.')
    refuse_test(runs, split)
    views = {}
    for r in runs:
        path = r.folder(root, mode) / f'{split}.npz'
        with np.load(path, allow_pickle=False) as f:
            view = {name: f[name] for name in ('pred', 'truth', 'gap', 'palette', 'by_digit_offset')}
        n = len(view['truth'])
        if (view['truth'].shape != (n,) or view['pred'].shape != (10, n)
                or view['gap'].shape != (10, n) or view['palette'].shape != (10, 3)
                or view['by_digit_offset'].shape != (10, 10) or n == 0):
            raise ValueError(f'Unexpected prediction shapes in {path}')
        if not np.all((view['gap'] >= 0) & (view['gap'] <= 1)):
            raise ValueError(f'Invalid top-two probability gaps in {path}')
        views[r] = view
    return views


def save_analysis_plot(fig, path):
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    atomic(path, lambda f: fig.savefig(f, format='png', dpi=170, bbox_inches='tight'))
    plt.show()
    plt.close(fig)


# %% distance
def probe_geometry(palette, alternatives):
    """Nearest RGB training color for the same digit, including its primary color."""
    digits = np.repeat(np.arange(10), 3)
    offsets = np.tile([7, 8, 9], 10)
    probe = (digits + offsets) % 10
    seen = (digits[:, None] + np.array((0,) + tuple(alternatives))) % 10
    if not alternatives or (probe[:, None] == seen).any():
        raise ValueError('Distance analysis requires the held-out probe design.')
    rgb64 = np.asarray(palette, dtype=np.float64)
    distances = np.linalg.norm(rgb64[:, None] - rgb64[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances[probe[:, None], seen].min(axis=1)
    # Neighboring colors on the palette ring can tie up to float32 rounding.
    adjacent = np.isclose(nearest, distances[probe].min(axis=1), atol=1e-6, rtol=0)
    return pd.DataFrame(dict(digit=digits, offset=offsets, probe_color=probe,
                             nearest_rgb=nearest, adjacent=adjacent))


def distance_tables(views):
    """Pair identical digit/offset cells within a seed and rate before averaging."""
    cells = []
    for r, v in views.items():
        ref = views[Run(r.p, 1, r.seed)]
        if not (np.array_equal(v['palette'], ref['palette']) and np.array_equal(v['truth'], ref['truth'])):
            raise ValueError(f'The K = 1 reference does not match {r.key}')
        geom = probe_geometry(v['palette'], r.alternatives)
        geom['adjacent_at_k1'] = probe_geometry(v['palette'], (1,))['adjacent']
        geom['accuracy'] = v['by_digit_offset'][:, 7:10].ravel()
        geom['delta_vs_k1_pp'] = geom.accuracy - ref['by_digit_offset'][:, 7:10].ravel()
        cells.append(geom.assign(id=r.key, p=r.p, k=r.k, seed=r.seed))
    cells = pd.concat(cells, ignore_index=True)
    per_run = cells.groupby(['p', 'k', 'seed'], as_index=False).agg(
        probe_pairs=('offset', 'size'), adjacent_pairs=('adjacent', 'sum'),
        mean_nearest_rgb=('nearest_rgb', 'mean'), probe_accuracy=('accuracy', 'mean'))
    # K = 1 membership stays fixed even when a color becomes adjacent at K = 3 or 6.
    paired = cells[cells.k != 1].groupby(
        ['p', 'k', 'seed', 'adjacent_at_k1'], as_index=False).agg(
            pairs=('offset', 'size'), delta_pp=('delta_vs_k1_pp', 'mean'))
    summary = paired.groupby(['p', 'k', 'adjacent_at_k1'], as_index=False).agg(
        seed_pairs=('pairs', 'sum'), mean_pp=('delta_pp', 'mean'),
        sd_pp=('delta_pp', 'std'), n_seeds=('seed', 'size'))
    return cells, per_run, paired, summary


def distance_report(views, output, split):
    cells, per_run, paired, summary = distance_tables(views)
    for name, table in [('pairs', cells), ('runs', per_run), ('paired', paired), ('summary', summary)]:
        save_csv(output / f'color_distance_{name}.csv', table)

    # The same palette is used at every rate. Count each seed only once.
    coverage = per_run.drop_duplicates(['k', 'seed']).pivot(
        index='k', columns='seed', values='adjacent_pairs')
    print('Probe pairs with a neighboring training color, out of 30 per seed')
    display(coverage)
    print('5% counterexamples · paired changes from K = 1, in percentage points')
    display(summary[summary.p == 5].round(3))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    x = np.arange(len(coverage))
    a.bar(x, coverage.mean(axis=1), color='#00766f', alpha=0.75, width=0.62)
    for i, seed in enumerate(coverage.columns):
        a.scatter(x + (i - (len(coverage.columns)-1)/2)*0.52/len(coverage.columns), coverage[seed],
                  color='#142d4b', s=25, zorder=3)
    a.set_xticks(x, [f'K = {k}' for k in coverage.index])
    a.set(ylim=(0, 32), ylabel='Pairs out of 30', title='Has an adjacent training color')
    rates = sorted(per_run.p.unique())
    for near, color, label in [(True, '#3952a0', 'Adjacent at K = 1'),
                                (False, '#c04f28', 'Farther at K = 1')]:
        part = summary[(summary.k == 6) & (summary.adjacent_at_k1 == near)]
        if part.empty:
            continue
        curve = part.set_index('p').reindex(rates)
        b.errorbar(range(len(rates)), curve.mean_pp, yerr=curve.sd_pp.fillna(0),
                   color=color, marker='o', capsize=3, label=label)
    b.axhline(0, lw=0.8, color='#444444')
    b.set_xticks(range(len(rates)), [f'{p:g}' for p in rates])
    b.set(xlabel='Counterexamples (%)', ylabel='Accuracy change (pp)',
          title='K = 6 minus K = 1 on the same pairs')
    b.legend(frameon=False, fontsize=9)
    fig.suptitle(f'Color distance · {split} · dots on bars show seeds, error bars show seed SD')
    save_analysis_plot(fig, output / 'color_distance.png')


# %% errors
def ring_neighbors(palette):
    """The two nearest distinct RGB colors of each palette entry, using probe_geometry's tolerance."""
    rgb64 = np.asarray(palette, dtype=np.float64)
    distances = np.linalg.norm(rgb64[:, None] - rgb64[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    near = np.isclose(distances, distances.min(axis=1, keepdims=True), atol=1e-6, rtol=0)
    if not (near.sum(axis=1) == 2).all():
        raise ValueError('Each palette color needs exactly two nearest neighbors.')
    return [tuple(np.flatnonzero(row).tolist()) for row in near]


def probe_cells(run, view):
    """One row per digit and probe offset with outcome rates and the seen colors beside the probe color.

    The owner of a displayed color is the digit whose aligned color it is. Rates are percentages of
    the views in each cell, so every digit–offset cell gets equal weight when averaged."""
    truth, pred = view['truth'], view['pred']
    neighbors = ring_neighbors(view['palette'])
    seen = (0,) + tuple(run.alternatives)
    rows = []
    for d in range(10):
        mask = truth == d
        if not mask.any():
            raise ValueError(f'No images of digit {d} in {run.key}')
        for offset in (7, 8, 9):
            color = (d + offset) % 10
            guess = pred[offset, mask]
            near = tuple(sorted(o for o in ((c - d) % 10 for c in neighbors[color]) if o in seen))
            rows.append(dict(digit=d, offset=offset, correct=100*(guess == d).mean(),
                             owner=100*(guess == color).mean(),
                             other=100*((guess != d) & (guess != color)).mean(),
                             seen_neighbors=len(near), neighbor_offsets=near))
    cells = pd.DataFrame(rows)
    if not np.allclose(cells.correct, view['by_digit_offset'][:, 7:10].ravel()):
        raise ValueError(f'Cell accuracy disagrees with by_digit_offset in {run.key}')
    return cells


def seed_then_mean(frame, keys):
    """Average cells within each seed, then give each contributing seed equal weight."""
    per_seed = frame.groupby(keys + ['seed'], as_index=False).agg(
        cells=('digit', 'size'), correct_pp=('d_correct', 'mean'),
        owner_pp=('d_owner', 'mean'), other_pp=('d_other', 'mean'))
    return per_seed.groupby(keys, as_index=False).agg(
        cells=('cells', 'sum'), seeds=('seed', 'nunique'), correct_pp=('correct_pp', 'mean'),
        correct_sd=('correct_pp', 'std'), owner_pp=('owner_pp', 'mean'), other_pp=('other_pp', 'mean'))


def error_tables(views):
    """Pair every K with K = 1 on the same handwriting, palette, digit and probe offset."""
    cells = []
    for r, v in views.items():
        ref = views[Run(r.p, 1, r.seed)]
        if not (np.array_equal(v['palette'], ref['palette']) and np.array_equal(v['truth'], ref['truth'])):
            raise ValueError(f'The K = 1 reference does not match {r.key}')
        cells.append(probe_cells(r, v).assign(id=r.key, p=r.p, k=r.k, seed=r.seed))
    cells = pd.concat(cells, ignore_index=True)

    runs = cells.groupby(['p', 'k', 'seed'], as_index=False).agg(
        correct=('correct', 'mean'), owner=('owner', 'mean'), other=('other', 'mean'),
        adjacent_cells=('seen_neighbors', lambda n: int((n > 0).sum())))
    # Undefined when a run makes no probe errors.
    runs['owner_share'] = 100*runs.owner/(runs.owner + runs.other).replace(0, np.nan)
    summary = runs.groupby(['p', 'k'])[['correct', 'owner', 'other', 'owner_share']].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(c) for c in summary.columns]

    base = cells[cells.k == 1].set_index(['p', 'seed', 'digit', 'offset'])
    moved = cells[cells.k != 1].join(base[['correct', 'owner', 'other', 'seen_neighbors', 'neighbor_offsets']],
                                     on=['p', 'seed', 'digit', 'offset'], rsuffix='_k1')
    for name in ('correct', 'owner', 'other'):
        moved['d_' + name] = moved[name] - moved[name + '_k1']
    transitions = seed_then_mean(moved, ['p', 'k', 'seen_neighbors_k1', 'seen_neighbors'])
    # The same single neighbor at K = 1 and K. Offset 0 keeps all aligned images in both runs.
    sole = moved[(moved.seen_neighbors_k1 == 1) & (moved.seen_neighbors == 1)
                 & (moved.neighbor_offsets == moved.neighbor_offsets_k1)].copy()
    sole['neighbor'] = np.where(sole.neighbor_offsets_k1.map(lambda o: o == (0,)), 'aligned', 'alternative')
    sole_rows = pd.concat([seed_then_mean(sole, ['p', 'k', 'neighbor']),
                           seed_then_mean(sole, ['p', 'k']).assign(neighbor='either')], ignore_index=True)
    return cells, runs, summary.reset_index(), transitions, sole_rows


def error_report(views, output, split):
    cells, runs, summary, transitions, sole = error_tables(views)
    for name, table in [('probe_error_cells', cells), ('probe_error_runs', runs),
                        ('probe_error_summary', summary), ('neighbor_transitions', transitions),
                        ('sole_neighbor', sole)]:
        save_csv(output / f'{name}.csv', table)
    print('5% counterexamples · probe views by outcome, cell-weighted percentages averaged over seeds')
    display(summary[summary.p == 5].round(2))
    print('Same single seen neighbor at K = 1 and K · changes in percentage points')
    display(sole[sole.p == 5].round(2))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout='constrained')
    part = summary[summary.p == 5].set_index('k')
    bottom = np.zeros(len(part))
    for name, color, label in [('correct', '#00766f', 'Correct'), ('owner', '#c04f28', "Color owner's digit"),
                               ('other', '#8a8f98', 'Other digit')]:
        a.bar([f'K = {k}' for k in part.index], part[name + '_mean'], bottom=bottom, color=color, label=label)
        bottom += part[name + '_mean'].to_numpy()
    a.set(ylim=(0, 100), ylabel='Percent of probe views', title='Outcome at offsets 7–9 (5%)')
    a.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(1, 1))
    rows = sole[(sole.p == 5) & (sole.k == 6)].set_index('neighbor').reindex(['aligned', 'alternative', 'either'])
    x = np.arange(len(rows))
    for i, (name, color, label) in enumerate([('correct_pp', '#00766f', 'Accuracy'),
                                              ('owner_pp', '#c04f28', 'Owner errors'),
                                              ('other_pp', '#8a8f98', 'Other errors')]):
        b.bar(x + (i - 1)*0.26, rows[name], width=0.26, color=color, label=label)
    b.axhline(0, lw=0.8, color='#444444')
    b.set_xticks(x, [f'{n}\n{int(c) if c == c else 0} cells · {int(s) if s == s else 0} seeds'
                     for n, c, s in zip(rows.index, rows.cells, rows.seeds)])
    b.set(ylabel='K = 6 minus K = 1 (pp)', title='Cells keeping the same single seen neighbor')
    b.legend(frameon=False, fontsize=9)
    fig.suptitle(f'Probe errors and nearby training colors · {split} · descriptive')
    save_analysis_plot(fig, output / 'probe_errors.png')


# %% confidence
HIGH_GAP = 0.90  # Descriptive threshold for saved predictions only.


def confidence_tables(views):
    """Count probe mistakes and corrections using a common frozen warm-up for each branch."""
    def pct(count, total):
        return 100 * count / total if total else np.nan

    rows = []
    for r, v in views.items():
        warm = views[r.warm()]
        if not (np.array_equal(v['truth'], warm['truth']) and np.array_equal(v['palette'], warm['palette'])):
            raise ValueError(f'Unmatched reference views for {r.key}')
        truth = v['truth'][None, :]
        wrong = v['pred'][7:10] != truth
        gap = v['gap'][7:10]
        close_wrong = wrong & (gap <= GAP)
        high_wrong = wrong & (gap >= HIGH_GAP)
        warm_wrong = warm['pred'][7:10] != truth
        warm_high = warm_wrong & (warm['gap'][7:10] >= HIGH_GAP)
        repaired = (warm_high & ~wrong).sum()
        rows.append(dict(id=r.key, p=r.p, k=r.k, seed=r.seed, method=r.method,
                         views=wrong.size, errors=wrong.sum(), close_errors=close_wrong.sum(),
                         confident_errors=high_wrong.sum(),
                         confident_error_pct=pct(high_wrong.sum(), wrong.size),
                         confident_share_of_errors_pct=pct(high_wrong.sum(), wrong.sum()),
                         close_share_of_errors_pct=pct(close_wrong.sum(), wrong.sum()),
                         warm_confident_errors=warm_high.sum(), corrected=repaired,
                         corrected_pct=pct(repaired, warm_high.sum())))
    runs = pd.DataFrame(rows)
    metrics = ['confident_error_pct', 'confident_share_of_errors_pct',
               'close_share_of_errors_pct', 'corrected_pct']
    summary = runs.groupby(['p', 'k', 'method'])[metrics].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    return runs, summary.reset_index()


def confidence_report(views, output, split):
    runs, summary = confidence_tables(views)
    save_csv(output / 'confidence_runs.csv', runs)
    save_csv(output / 'confidence_summary.csv', summary)
    display(runs[['p', 'seed', 'method', 'views', 'errors', 'confident_errors',
                  'confident_error_pct', 'warm_confident_errors', 'corrected', 'corrected_pct']].round(2))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout='constrained')
    methods = ['warm', 'ft_weighted', 'weighted_grpo', 'gap_route', 'random_route']
    labels = ['Warm-up', 'Weighted CE', 'Weighted GRPO', 'Gap routing', 'Random routing']
    for ax, metric, title in zip(axes, ['confident_error_pct', 'corrected_pct'],
                                  ['Confident errors / all probe views',
                                   'Corrected / confident warm-up errors']):
        start = int(metric == 'corrected_pct')
        data = summary[summary.method.isin(methods[start:])]
        for i, (p, part) in enumerate(data.groupby('p')):
            tab = part.set_index('method').reindex(methods[start:])
            x = np.arange(len(tab)) + (i - (data.p.nunique()-1)/2)*0.18
            ax.errorbar(x, tab[metric+'_mean'], yerr=tab[metric+'_std'].fillna(0),
                        color=['#00766f', '#c04f28'][i], label=f'{p:g}% conflicts',
                        fmt='o', capsize=3)
        ax.set_xticks(range(len(labels[start:])), labels[start:], rotation=22, ha='right')
        ax.set(title=title, ylabel='Percent')
        if data[metric+'_mean'].isna().all():
            ax.text(0.5, 0.5, 'No qualifying errors', transform=ax.transAxes, ha='center')
        else:
            ax.set_ylim(bottom=min(-0.5, ax.get_ylim()[0]))
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f'Confident mistakes · {split} · gap ≥ {HIGH_GAP:.2f} · mean ± seed SD when available')
    save_analysis_plot(fig, output / 'confidence.png')


# %% all_ten
def all_ten_tables(frame, views):
    """A handwriting sample passes only if its digit is correct at every offset."""
    rows = []
    for r, v in views.items():
        correct = (v['pred'] == v['truth'][None, :]).all(axis=0)
        rows.append(dict(id=r.key, images=len(correct), all_ten_count=int(correct.sum()),
                         all_ten=100.0 * correct.mean()))
    scores = pd.DataFrame(rows)
    if set(scores.id) != set(frame.id):
        raise ValueError('Prediction files and selected runs differ.')
    combined = frame.merge(scores, on='id', validate='one_to_one')
    summary = combined.groupby(['model', 'method', 'p', 'k'], as_index=False).agg(
        all_colors_mean=('all_colors', 'mean'), all_ten_mean=('all_ten', 'mean'),
        all_ten_std=('all_ten', 'std'), n_seeds=('seed', 'size'))
    return combined, summary


def all_ten_report(frame, views, output, split):
    combined, summary = all_ten_tables(frame, views)
    save_csv(output / 'all_ten_summary.csv', summary)
    display(summary.round(3))
    fig, ax = plt.subplots(figsize=(7.4, 4.5), layout='constrained')
    for model, g in summary.groupby('model'):
        ax.scatter(g.all_colors_mean, g.all_ten_mean, s=44, alpha=0.8, label=model.upper())
    ax.plot([0, 100], [0, 100], ls='--', color='#87909b', lw=1)
    ax.set(xlabel='All-color accuracy (%)', ylabel='Handwriting correct in all ten colors (%)',
           xlim=(-2, 102), ylim=(-2, 102), title=f'Consistency across recolorings · {split}')
    ax.legend(frameon=False, loc='upper left')
    save_analysis_plot(fig, output / 'all_ten.png')
    return combined


# %% placement
PLACEMENT_METRICS = ('center', 'offset_7', 'offset_9', 'all_ten')


def placement_tables(frame, views):
    """Accuracy at each probe offset for the ring arms. Offset 8 is the center of the unseen arc."""
    rows = []
    for r, v in views.items():
        cell = v['by_digit_offset']
        passed = (v['pred'] == v['truth'][None, :]).all(axis=0)
        rows.append(dict(id=r.key, offset_7=cell[:, 7].mean(), center=cell[:, 8].mean(),
                         offset_9=cell[:, 9].mean(), all_ten=100*passed.mean()))
    scores = frame.merge(pd.DataFrame(rows), on='id', validate='one_to_one')
    pairs = []
    for a, b in (('D', 'C'), ('B', 'A'), ('D', 'B')):
        left, right = (scores[scores.arm == arm].set_index('seed') for arm in (a, b))
        if left.empty or right.empty:
            continue
        assert set(left.index) == set(right.index)
        for metric in PLACEMENT_METRICS:
            delta = left[metric] - right[metric]
            pairs.append(dict(comparison=f'{a} minus {b}', metric=metric, mean_pp=delta.mean(),
                              sd_pp=delta.std(), n=len(delta), **{f'seed_{s}': x for s, x in delta.items()}))
    pairs = add_intervals(pd.DataFrame(pairs)) if pairs else pd.DataFrame()
    return scores, pairs


def placement_report(frame, views, output, split):
    if split != 'validation':
        raise ValueError('Study 09 is validation-only.')
    scores, pairs = placement_tables(frame, views)
    save_csv(output / 'placement_scores.csv', scores)
    save_csv(output / 'placement_paired.csv', pairs)
    metrics = list(PLACEMENT_METRICS) + ['probe', 'aligned', 'flip']
    print('Mean percentage by arm')
    display(scores.groupby('arm')[metrics].mean().round(2))
    if not pairs.empty:
        display(pairs.drop(columns=[c for c in pairs if c.startswith('seed_')]).round(2))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2), layout='constrained')
    for arm, g in scores.groupby('arm'):
        color = ARM_COLORS['ABCD'.index(arm)]
        values = g[['offset_7', 'center', 'offset_9']]
        a.errorbar([7, 8, 9], values.mean(), yerr=values.std().fillna(0), marker='o', capsize=3,
                   color=color, label=BARS[9][2]['ABCD'.index(arm)])
    a.set(xticks=[7, 8, 9], xlabel='Probe offset (8 is the center of the unseen arc)',
          ylabel='Accuracy (%)', ylim=(-3, 103), title='Accuracy across the unseen arc')
    a.legend(frameon=False, fontsize=8)
    primary = pairs[(pairs.comparison == 'D minus C') & (pairs.metric == 'center')] if not pairs.empty else pairs
    if len(primary):
        stat = primary.iloc[0]
        seeds = [c for c in pairs if c.startswith('seed_') and np.isfinite(stat[c])]
        b.scatter([int(c[5:]) for c in seeds], stat[seeds].astype(float), color='#293c78', s=40, zorder=3)
        b.axhline(stat.mean_pp, color='#00766f', label=f'Mean {stat.mean_pp:+.2f} pp')
        if stat.n > 1:
            b.axhspan(stat.ci95_low_pp, stat.ci95_high_pp, color='#00766f', alpha=.14,
                      label=f'95% CI [{stat.ci95_low_pp:.2f}, {stat.ci95_high_pp:.2f}]')
        b.legend(frameon=False, fontsize=9)
    b.axhline(0, lw=0.8, color='#444444')
    b.set(xlabel='Seed', ylabel='D minus C at offset 8 (pp)', title='Same nearby examples, spread versus clustered')
    fig.suptitle(f'Color placement on a ring palette · {split} · exploratory')
    save_analysis_plot(fig, output / 'placement.png')
    return scores, pairs
