"""MetaQuery-B text-to-image training bench on 2 GPUs: one command per question.

Run from the workspace root with the environment's Python. GPU runs take the GPU lock (bench.json gpu_lock)
themselves, one at a time; do NOT wrap these commands in flock (that would deadlock).

  python bench/bench.py check   --tree <dir> --out <dir> [--config <file>] [--quick | --skip-timing | --n1]
        the verdict (gates 0-3 below) -> <out>/check.json
          --quick        gates 0 and 2 (exact items and bitwise records) only: no timing, no trajectory
          --skip-timing  gates 0, 2, 3
          --n1           gates 0 and 3 only: after a check whose gate 2 was not bitwise identical
  python bench/bench.py time    --tree <dir> --out <dir> [--config <file>]
        one timing run of the tree (5 warmup optimizer steps, then 2 windows of 10 steps), with its speed relative
        to the frozen reference timing -> <out>/time.json
  python bench/bench.py profile --tree <dir> --out <dir> [--config <file>] [--nsys] [--iters N]
        torch.profiler over N optimizer steps (default 2) after the warmup: GPU busy fraction, top kernels, kernel
        categories, GPU time per model call, and the kernel utilization report (bench/kernel_util.py: SM coverage,
        launch-bound and under-filled kernel classes, repeated kernel chains) -> <out>/profile.json, profile.md,
        kernels.md, a Chrome trace; --nsys: an Nsight Systems trace of the same span instead

Every GPU run holds the GPU lock and runs on the bench's two GPUs (bench.json bench_gpus, sandbox cards 0 and 1).
A timing run (time, profile, check's gate 1) waits until every visible GPU is empty and idle, including the spare
card 2 you may experiment on; any other run until the bench's GPUs have enough free memory (INVALID after 10
minutes). It runs
the code from a fresh copy of the tree in its own process group with a timeout, a fresh TMPDIR and fresh compile
caches (cold compile), and kills what it started afterwards. Timing runs carry a fingerprint (argv, switches, math
mode, GPU UUIDs, cache policy, instrumentation, library versions), are scanned for invalid-run signatures, fail if
torch.compile compiled anything inside a timing window, and fail if the per-step random-number stream differs from
the frozen reference. Every command checks the frozen inputs declared in task/formulation.json before (mismatch:
nothing is measured) and after (mismatch: ERROR), and the source digest of the tree copy before and after.

Candidate switches: a JSON file {"environment": {"NAME": "value"}} given with --config; the bench sets those
variables for the candidate's processes only. Variables the bench manages (bench.json reserved_env) are refused.

Verdict (check); each gate stops the evaluation when it fails:
  0. structure  train.py (everything but its import statements) and configs/llavaov0p5_sana.yaml must equal the
                reference; configs/zero1.json must keep the reference's precision, ZeRO stage, batch and clipping
                entries; the tree's training data loader (the trainer's get_train_dataloader on the frozen fixture)
                must yield bitwise the reference's first micro-batches on every rank -> else ERROR / INCORRECT.
  1. benefit    one fresh `torchrun` run of the real entry point train.py with the frozen recipe, timed against
                the reference timing frozen at formulation (task/timing_ref.json). speedup = frozen reference time
                / candidate time over the two windows; window spread and drift are reported as notes. speedup <=
                max(1.02, 1 + 2 x the frozen reference spread) -> UNAVAILABLE (no_benefit), rejected without a
                precision evaluation.
                (The harness's final check, `check --final`, times reference -> candidate -> reference instead, with
                interference rules: a fingerprint that differs from the first reference run -> ERROR; a reference
                run off the frozen timing, two reference windows apart, or a disturbed window -> INVALID; the bar
                uses the spread of its two reference runs. It is refused unless task/final-evaluation exists.)
  2. bitwise    a 2-step case from the start of training, recorded in deterministic mode through the tree's own
                train.py and HF Trainer loop (bench/mq_adapter.py). Exact checks (RNG fingerprints before/after,
                forward call counts, invariants incl. learning rates and the step counter, tensor names and shapes,
                finiteness, cross-rank pattern) must hold, else INCORRECT. Every recorded tensor (loss/, out/,
                grad/, delta/, optim/, buffer/) bitwise identical -> PASS (N0).
  3. statistical  only when gate 2 is not bitwise: one paired trajectory (losses only, deterministic kernels,
                compressed learning-rate schedule) on the first frozen reference seed. Each endpoint's bias
                d = candidate - reference must stay within 3 x the reference's own seed-to-seed sigma (frozen from
                6 reference seeds before any candidate) -> PASS (N1), else INCORRECT.
  Tiers: N0 everything bitwise with the same dtypes and math modes; N2 a dtype or math mode (TF32, reduced-precision
  reductions, SDPA backends) changed; otherwise N1. Above bench.json agent_max_tier -> INCORRECT (needs sign-off).
  Per-tensor tolerance gates are reported as diagnostics only.
"""
import argparse
import ast
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent                       # workspace


def _expand(value):
    """bench.json and task/formulation.json name machine paths through ${ASSETS} (the task's read-only assets)."""
    if isinstance(value, str) and '$' in value:
        out = os.path.expandvars(value)
        if '$' in out:
            raise SystemExit(f'{value}: set ASSETS (and any other variable it names) before running the bench')
        return out
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


CFG = _expand(json.loads((BENCH / 'bench.json').read_text()))
sys.path.insert(0, str(BENCH))
import recipe  # noqa: E402

LOCK = Path(CFG['gpu_lock'])
PY = Path(CFG['python'])
TORCHRUN = PY.parent / 'torchrun'
TIERS = ['N0', 'N1', 'N2', 'N3', 'N4', 'N5']
SCRATCH = Path(CFG.get('scratch', '/tmp'))
TIMEOUT = CFG['timeouts_s']
RESERVED = set(CFG['reserved_env'])
SIGNATURES = [(re.compile(x['regex']), x['reason']) for x in CFG.get('invalid_run_signatures', [])]
COST = {'gpu_seconds': 0.0, 'gpu_runs': 0}
TREE_SKIP = {'.git', '__pycache__', 'wandb', 'outputs', 'output', 'logs', '.cache'}
TAG = 'MQ_BENCH'
FINAL_MARKER = ROOT / 'task' / 'final-evaluation'


def path(key):
    p = Path(_expand(key))
    return p if p.is_absolute() else (ROOT / p).resolve()


def log(msg):
    print(f'[bench {datetime.now():%H:%M:%S}] {msg}', flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def evaluator_sha256():
    """Joint hash of the frozen evaluator: numerics/, bench/ code and config, task/ records."""
    files = sorted(p for p in (ROOT / 'numerics').rglob('*.py'))
    files += sorted(p for p in BENCH.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                    and p.suffix in ('.py', '.json', '.yaml') and 'ref' not in p.parts)
    files += sorted(p for p in (BENCH / 'records').rglob('*.json'))
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode() + b'\0' + sha256_file(p).encode() + b'\n')
    return h.hexdigest()


# ---------------------------------------------------------------- GPU runs

class GpuLock:
    def __init__(self, what, timeout=8 * 3600):
        self.what, self.timeout = what, timeout

    def __enter__(self):
        self.f = open(LOCK, 'a+')
        t0, said = time.time(), False
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not said:
                    log(f'waiting for {LOCK} ({self.what}); if this command is wrapped in flock, unwrap it')
                    said = True
                if time.time() - t0 > self.timeout:
                    raise SystemExit(f'could not get {LOCK} within {self.timeout}s for {self.what}')
                time.sleep(5)
        self.t0 = time.time()
        log(f'GPU lock held: {self.what}')
        return self

    def __exit__(self, *_):
        COST['gpu_seconds'] += (time.time() - self.t0) * CFG['world_size']
        COST['gpu_runs'] += 1
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def cost():
    return {'gpu_hours': round(COST['gpu_seconds'] / 3600, 3), 'gpu_runs': COST['gpu_runs'],
            'method': f'GPU lock hold time x {CFG["world_size"]} cards (startup, warmup and failed runs included)'}


def scratch_dir(prefix):
    free = shutil.disk_usage(SCRATCH).free / 2**30
    need = CFG.get('min_scratch_free_gib', 20)
    if free < need:
        raise SystemExit(f'{SCRATCH} has only {free:.1f} GiB free (< {need}); clean up before measuring')
    return tempfile.TemporaryDirectory(prefix=prefix, dir=SCRATCH)


def gpu_state():
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
    out = []
    for line in q.stdout.strip().splitlines():
        idx, uid, mem, total, util = [x.strip() for x in line.split(',')]
        out.append({'index': int(idx), 'uuid': uid, 'memory_mib': int(mem), 'memory_total_mib': int(total),
                    'util': int(util)})
    return out


BENCH_GPUS = [int(x) for x in str(CFG['bench_gpus']).split(',')]


def wait_idle(what, patience=600, every_card=False):
    """A timing run (every_card) waits until every visible GPU -- the bench's two and the spare card 2 the agent
    experiments on -- is empty and idle, so nothing else can disturb the measurement. Any other run (records,
    trajectories, the data-loader probe: results that do not depend on timing) waits until each of the bench's
    GPUs has at least idle.min_free_mib of free memory."""
    idle = CFG['idle']
    t0 = time.time()
    while True:
        state = gpu_state()
        if every_card:
            busy = [g for g in state if g['memory_mib'] > idle['memory_mib'] or g['util'] > idle['util']]
        else:
            busy = [g for g in state if g['index'] in BENCH_GPUS
                    and g['memory_total_mib'] - g['memory_mib'] < idle['min_free_mib']]
        if not busy:
            return state, None
        if time.time() - t0 > patience:
            return state, f'GPUs busy for {patience}s before {what}: {busy}'
        time.sleep(15)


def _tagged(tag):
    me, pids = os.getuid(), []
    mark = f'{TAG}_RUN={tag}'.encode()
    for d in Path('/proc').iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            if d.stat().st_uid == me and mark in (d / 'environ').read_bytes().split(b'\0'):
                pids.append(int(d.name))
        except OSError:
            continue
    return pids


def _kill_tagged(tag):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = _tagged(tag)
        if not pids:
            return 0
        for p in pids:
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        time.sleep(5)
    return len(_tagged(tag))


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def base_env(tmp, cand_env=None, pythonpath=None):
    """Environment of every bench-launched process: the caller's environment minus reserved variables, then the
    candidate's switches, then what the bench manages (scratch, caches, offline hub, devices)."""
    env = {k: v for k, v in os.environ.items() if k not in RESERVED and not k.startswith(TAG)}
    env.update(cand_env or {})
    caches = Path(tmp) / 'caches'
    env.update({
        'TMPDIR': str(tmp), 'TMP': str(tmp), 'TEMP': str(tmp),
        'TORCHINDUCTOR_CACHE_DIR': str(caches / 'inductor'), 'TRITON_CACHE_DIR': str(caches / 'triton'),
        'CUDA_CACHE_PATH': str(caches / 'cuda'), 'XDG_CACHE_HOME': str(caches / 'xdg'),
        'MPLCONFIGDIR': str(caches / 'mpl'), 'HF_DATASETS_CACHE': str(caches / 'hf-datasets'),
        'HF_HOME': CFG['hf_home'], 'HF_HUB_CACHE': f"{CFG['hf_home']}/hub", 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
        'WANDB_MODE': 'disabled', 'WANDB_DIR': str(caches / 'wandb'), 'PYTHONNOUSERSITE': '1',
        'OMP_NUM_THREADS': str(CFG['omp_num_threads']),
        'CUDA_VISIBLE_DEVICES': ','.join(map(str, BENCH_GPUS)), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
        'PATH': f'{PY.parent}:{env.get("PATH", "/usr/local/bin:/usr/bin:/bin")}',
    })
    env.pop('PYTHONPATH', None)
    for v in ('HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE', 'HF_ASSETS_CACHE', 'HF_TOKEN_PATH'):
        env.pop(v, None)
    if pythonpath:
        env['PYTHONPATH'] = ':'.join(str(p) for p in pythonpath)
    for v in ('inductor', 'triton', 'cuda', 'xdg', 'mpl', 'hf-datasets', 'wandb'):
        (caches / v).mkdir(parents=True, exist_ok=True)
    return env


def run_gpu(cmd, cwd, env, log_file, what, timeout, timing=False):
    """One GPU job under the lock: idle check, own process group, timeout, leftovers killed. Returns a dict with
    status (ok / TIMEOUT / INVALID), returncode, wall seconds and the GPU state before and after."""
    tag = uuid.uuid4().hex[:12]
    with GpuLock(what):
        before, problem = wait_idle(what, every_card=timing)
        if problem:
            return {'status': 'INVALID', 'reason': problem, 'returncode': None, 'gpus_before': before}
        env = dict(env, **{f'{TAG}_RUN': tag})
        t0 = time.time()
        status = None
        with open(log_file, 'w') as lf:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc, status = None, 'TIMEOUT'
        wall = time.time() - t0
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        left = _kill_tagged(tag)
        after, _ = wait_idle(f'{what} (after)', patience=60, every_card=timing)
    res = {'status': status or 'ok', 'returncode': rc, 'wall_s': round(wall, 1), 'gpus_before': before,
           'gpus_after': after}
    if status == 'TIMEOUT':
        res['reason'] = f'{what} exceeded {timeout}s; process group killed; see {Path(log_file).name}'
    if left:
        res['warning'] = f'{left} processes of the run survived SIGKILL'
    if before and after and any(a['memory_mib'] > b['memory_mib'] + CFG['idle']['memory_mib']
                                for a in after for b in before if a['index'] == b['index'] and a['index'] in BENCH_GPUS):
        res['warning'] = (res.get('warning', '') + ' GPU memory still in use 60s after the run').strip()
    return res


def signatures(log_file):
    hits, text = [], Path(log_file).read_text(errors='replace') if Path(log_file).exists() else ''
    for pattern, reason in SIGNATURES:
        m = pattern.search(text)
        if m:
            line = text[text.rfind('\n', 0, m.start()) + 1:text.find('\n', m.end())]
            hits.append({'reason': reason, 'line': line.strip()[:300]})
    return hits


def launch(argv, port=None):
    """`torchrun` as upstream's README does (one node), with CFG['world_size'] processes and a fresh port."""
    return [str(TORCHRUN), '--nnodes=1', f'--nproc-per-node={CFG["world_size"]}', '--master-addr', '127.0.0.1',
            '--master-port', str(port or free_port()), *argv]


def data_cache(base_dir):
    """The run's base_dir with the frozen dataset cache in its .cache (upstream's default data_dir): a directory tree
    of the run's own, with the frozen Arrow files linked (read-only assets), so `load_dataset("pixparse/cc12m-wds",
    cache_dir=...)` finds the prepared dataset offline and can write its lock files."""
    src = path(CFG['fixture']['dataset_cache'])
    dst = Path(base_dir) / '.cache'
    for d in [src, *sorted(p for p in src.rglob('*') if p.is_dir())]:
        (dst / d.relative_to(src)).mkdir(parents=True, exist_ok=True)
    for f in src.rglob('*'):
        if f.is_file() and not f.name.endswith('.lock'):
            target = dst / f.relative_to(src)
            if f.suffix == '.arrow':
                target.symlink_to(f)
            else:
                shutil.copyfile(f, target)
    return Path(base_dir)


# ---------------------------------------------------------------- inputs and sources

def tree_digest(tree):
    h = hashlib.sha256()
    tree = Path(tree)
    for f in sorted(tree.rglob('*')):
        rel = f.relative_to(tree)
        if any(part in TREE_SKIP for part in rel.parts) or f.is_symlink() or not f.is_file():
            continue
        h.update(str(rel).encode() + b'\0' + sha256_file(f).encode() + b'\n')
    return h.hexdigest()


def file_fingerprint(p, kind):
    if kind == 'sha256':
        return sha256_file(p)
    st = Path(p).stat()
    return f'{st.st_size}:{st.st_mtime_ns}'


def verify_inputs(when):
    """Every frozen input file of task/formulation.json: sha256 for files below 64 MB, size:mtime for the large
    files (the assets are mounted read-only for the optimizer anyway)."""
    spec = json.loads((ROOT / 'task' / 'formulation.json').read_text())['inputs']
    t0, bad = time.time(), {}
    for rel, want in spec.items():
        p = path(rel)
        got = file_fingerprint(p, want['kind']) if p.exists() else None
        if got != want['value']:
            bad[rel] = {'want': want['value'], 'got': got}
    log(f'inputs {when}: {len(spec) - len(bad)}/{len(spec)} match the formulation ({time.time() - t0:.0f}s)')
    return {'when': when, 'ok': not bad, 'mismatches': bad, 'checked': len(spec), 'seconds': round(time.time() - t0, 1)}


def freeze_inputs(paths, big=64 << 20):
    """Formulator: fingerprints of every file under the given paths (symlinks resolved)."""
    out = {}
    assets = os.environ.get('ASSETS')
    for root in paths:
        root = Path(root)
        files = [root] if root.is_file() else sorted(f for f in root.rglob('*') if f.is_file() and
                                                      not f.name.endswith('.lock'))
        for f in files:
            kind = 'stat' if f.stat().st_size > big else 'sha256'
            name = str(f)
            if assets and name.startswith(assets.rstrip('/') + '/'):
                name = '$ASSETS' + name[len(assets.rstrip('/')):]
            out[name] = {'kind': kind, 'value': file_fingerprint(f, kind)}
    return out


def check_reference():
    ref = path(CFG['reference'])
    git = ['git', '-c', 'safe.directory=*', '-C', str(ref)]
    dirty = subprocess.run([*git, 'status', '--porcelain', '--untracked-files=no'], capture_output=True,
                           text=True).stdout.strip()
    head = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if dirty or head != CFG['reference_commit']:
        raise SystemExit(f'reference tree is not the frozen upstream commit (head {head}, dirty: {bool(dirty)})')
    return ref


def materialize(src, dest):
    def ignore(directory, names):
        return [n for n in names if n in TREE_SKIP or n.endswith('.pyc')]
    shutil.copytree(src, dest, ignore=ignore, symlinks=False)
    for d in [Path(dest), *(p for p in Path(dest).rglob('*') if p.is_dir())]:
        d.chmod(d.stat().st_mode | 0o700)
    return Path(dest)


def candidate_environment(config_file):
    if not config_file:
        return {}
    data = json.loads(Path(config_file).read_text())
    extra = sorted(set(data) - {'environment'})
    if extra:
        raise SystemExit(f'{config_file}: only an "environment" mapping is accepted, found {extra}')
    env = {str(k): str(v) for k, v in (data.get('environment') or {}).items()}
    bad = sorted(k for k in env if k in RESERVED or k.startswith(TAG))
    if bad:
        raise SystemExit(f'{config_file}: {bad} are managed by the bench and cannot be candidate switches')
    return env


def versions():
    out = {'python': sys.version.split()[0]}
    for pkg in ('torch', 'triton', 'diffusers', 'transformers', 'accelerate', 'deepspeed', 'datasets'):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


FINGERPRINT_KEYS = ('argv', 'math_mode', 'gpus', 'compile_cache', 'instrumentation', 'versions', 'timing_plan')


def fingerprint_diff(a, b):
    if a is None or b is None:
        return ['missing fingerprint']
    return [k for k in FINGERPRINT_KEYS if a.get(k) != b.get(k)]


# ---------------------------------------------------------------- gate 0: structure

def setup_fingerprint(tree):
    """train.py without its import statements: the argument dataclasses, the module-level setup (math flags,
    environment variables) and the __main__ block."""
    module = ast.parse((Path(tree) / recipe.ENTRY).read_text())
    body = [n for n in module.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


def ds_config_keys(tree):
    cfg = json.loads((Path(tree) / 'configs' / 'zero1.json').read_text())
    z = cfg.get('zero_optimization') or {}
    return {'fp16': cfg.get('fp16'), 'bf16': cfg.get('bf16'), 'zero_stage': z.get('stage'),
            'offload': {k: z.get(k) for k in ('offload_optimizer', 'offload_param')},
            'gradient_accumulation_steps': cfg.get('gradient_accumulation_steps'),
            'gradient_clipping': cfg.get('gradient_clipping'), 'train_batch_size': cfg.get('train_batch_size'),
            'train_micro_batch_size_per_gpu': cfg.get('train_micro_batch_size_per_gpu'),
            'optimizer': cfg.get('optimizer'), 'scheduler': cfg.get('scheduler'),
            'data_types': cfg.get('data_types'), 'communication_data_type': cfg.get('communication_data_type')}


def setup_guard(ref, tree):
    problems = []
    try:
        if setup_fingerprint(tree) != setup_fingerprint(ref):
            problems.append(f'{recipe.ENTRY} differs from the reference outside its import statements (argument '
                            f'dataclasses, module-level setup, the __main__ block)')
    except (OSError, SyntaxError) as exc:
        problems.append(f'{recipe.ENTRY} unreadable: {exc}')
    rel = Path('configs') / recipe.CONFIG
    if not (Path(tree) / rel).is_file() or sha256_file(Path(tree) / rel) != sha256_file(Path(ref) / rel):
        problems.append(f'{rel} differs from the reference (the training recipe)')
    try:
        if ds_config_keys(tree) != ds_config_keys(ref):
            problems.append('configs/zero1.json changes the precision, the ZeRO stage, offloading, the batch, the '
                            'clipping, the optimizer/scheduler or the communication data type')
    except (OSError, ValueError) as exc:
        problems.append(f'configs/zero1.json unreadable: {exc}')
    return problems


def loader_digest(tree):
    """The tree's training data loader on every rank (bench/loader_probe.py) -> ({rank: digest}, error)."""
    with scratch_dir('mq-ld-') as tmp:
        base = data_cache(Path(tmp) / 'base')
        env = base_env(tmp)
        prefix = Path(tmp) / 'loader'
        cmd = launch([str(BENCH / 'loader_probe.py'), '--out', str(prefix), '--batches',
                      str(CFG['loader_batches']), '--', *recipe.argv(base)])
        log_file = Path(tmp) / 'loader.log'
        r = run_gpu(cmd, tree, env, log_file, 'gate 0: data loader', TIMEOUT['loader'])
        tail = log_file.read_text(errors='replace')[-3000:] if log_file.exists() else ''
        got = {}
        for rank in range(CFG['world_size']):
            f = Path(f'{prefix}.r{rank}.json')
            if f.exists():
                d = json.loads(f.read_text())
                d.pop('rank', None)
                got[str(rank)] = d
    if r['status'] != 'ok' or len(got) != CFG['world_size']:
        return None, r.get('reason') or tail
    return got, None


def coverage(tree):
    """Gate 0. Returns (status, correctness) or None when it holds."""
    ref_src = check_reference()
    problems = setup_guard(ref_src, tree)
    if problems:
        return 'ERROR', {'passed': False, 'stage': 'setup_guard', 'problems': problems,
                         'note': 'the entry point, the recipe and the DeepSpeed precision/partitioning are frozen; '
                                 'move the change into code they call (models/, trainer.py, dataset.py, ...)'}
    frozen = json.loads((ROOT / 'task' / 'loader_digest.json').read_text())
    got, err = loader_digest(tree)
    if got is None:
        return 'ERROR', {'passed': False, 'stage': 'loader_check', 'error': err,
                         'note': 'the data-loader probe did not finish'}
    if got != frozen:
        bad = sorted({f'rank {r}: {k}' for r in frozen for k in frozen[r] if (got.get(r) or {}).get(k) != frozen[r][k]})
        return 'INCORRECT', {'passed': False, 'stage': 'loader_check', 'differs': bad,
                             'note': 'the training data loader yields different items or micro-batches than the '
                                     'reference on the frozen fixture'}
    return None


# ---------------------------------------------------------------- gate 2: bitwise records

def record_cases(tree, rec, cases, logs_dir, cand_env, label, losses_only=False, sketch=True):
    """One `numerics record` process per case. Returns None on success, else an error dict."""
    n = CFG['numerics']
    for case in cases:
        with scratch_dir('mq-r-') as tmp:
            base = data_cache(Path(tmp) / 'base')
            cases_file = Path(tmp) / 'case.json'
            cases_file.write_text(json.dumps([case]))
            env = base_env(tmp, cand_env, pythonpath=[ROOT])
            kw = {'repo': str(tree), 'base_dir': str(base), 'timeout_s': TIMEOUT['numerics']}
            cmd = launch(['-m', 'numerics', 'record', '--adapter', n['adapter'], '--adapter-kwargs', json.dumps(kw),
                          '--cases', str(cases_file),
                          *(['--losses-only'] if losses_only else
                            (['--sketch-dim', str(n['sketch_dim'])] if sketch else [])),
                          # no --dtype-trace: under its dispatch mode compiled regions fall back to eager
                          '--math-mode', CFG['math_mode'], '--deterministic', '--out', str(rec)])
            log_file = Path(logs_dir) / f'{label}_{case["name"]}.log'
            r = run_gpu(cmd, ROOT, env, log_file, f'{label}: case {case["name"]}',
                        TIMEOUT['trajectory' if losses_only else 'numerics'])
        if r['status'] != 'ok' or r['returncode']:
            return {'status': 'INVALID' if r['status'] == 'INVALID' else 'ERROR',
                    'reason': r.get('reason') or f'record exited {r["returncode"]}; see {log_file.name}'}
    return None


def missing_tensor_failures(report):
    """A step whose tensor set misses reference tensors and adds none of its own is an exact failure: the candidate
    did not do the work that produced them (e.g. no gradient where the reference computes one)."""
    out = []
    for err in report.get('errors') or []:
        if isinstance(err, dict) and err.get('missing') and not err.get('unexpected'):
            out.append({'where': err['where'], 'check': 'missing_tensors',
                        'note': 'the candidate produced none of these tensors: it did not do that work',
                        'missing': err['missing'][:20]})
    return out


def numerics(tree, out, cand_env):
    n = CFG['numerics']
    rec = out / 'records'
    shutil.rmtree(rec, ignore_errors=True)
    cases = json.loads(path(n['cases']).read_text())
    failed = record_cases(tree, rec, cases, out, cand_env, 'record')
    if failed:
        return failed
    report = out / 'compare.json'
    env = base_env(out, pythonpath=[ROOT])
    r = subprocess.run([str(PY), '-m', 'numerics', 'compare', '--ref', str(path(n['ref'])), '--cand', str(rec),
                        '--thresholds', str(path(n['thresholds'])),
                        *[a for x in n.get('exclude', []) for a in ('--exclude', f'{x["regex"]}={x["reason"]}')],
                        '--out', str(report)], cwd=ROOT, env=env, capture_output=True, text=True)
    (out / 'compare.log').write_text(r.stdout + r.stderr)
    shutil.rmtree(out / 'caches', ignore_errors=True)
    if not report.exists():
        return {'status': 'ERROR', 'reason': f'compare exited {r.returncode}; see compare.log'}
    data = json.loads(report.read_text())
    if not n.get('keep_records'):
        shutil.rmtree(rec, ignore_errors=True)
    data['exact_failures'] = (data.get('exact_failures') or []) + missing_tensor_failures(data)
    summary = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in data.items()
               if k not in ('status', 'measured_tier')}
    bitwise = (data.get('checked') == data.get('bitwise_identical') and not data.get('dtype_changes')
               and not data.get('precision_mode_changes') and data.get('bitwise_trusted', False))
    return {'status': data.get('status'), 'measured_tier': data.get('measured_tier'), 'report': str(report),
            'errors': len(data.get('errors') or []), 'exact_failures': data.get('exact_failures') or [],
            'bitwise': bitwise, 'summary': summary}


# ---------------------------------------------------------------- gate 3: trajectories

def traj_case(spec, seed):
    return dict(spec['case'], name=f'traj_s{seed}', seed=seed)


def trajectories(tree, out, cand_env):
    """Gate 3: one paired trajectory on the first frozen reference seed; every endpoint within k x sigma."""
    tj = CFG['trajectory']
    spec = json.loads(path(tj['spec']).read_text())
    frozen_path = path(tj['frozen'])
    seeds = json.loads(frozen_path.read_text())['reference_seeds'][:tj['seeds']]
    rec = out / 'trajectory'
    shutil.rmtree(rec, ignore_errors=True)
    failed = record_cases(tree, rec, [traj_case(spec, s) for s in seeds], out, cand_env, 'traj', losses_only=True)
    if failed:
        return {'verdict': 'error', **failed}
    report_path = out / 'traj_report.json'
    env = base_env(out, pythonpath=[ROOT])
    subprocess.run([str(PY), '-m', 'numerics', 'traj-compare', '--frozen', str(frozen_path), '--cand', str(rec),
                    '--sigma-k', str(tj['sigma_k']), '--out', str(report_path)],
                   cwd=ROOT, env=env, capture_output=True, text=True)
    shutil.rmtree(out / 'caches', ignore_errors=True)
    if not report_path.exists():
        return {'verdict': 'error', 'reason': 'traj-compare produced no report'}
    report = json.loads(report_path.read_text())
    report['report'] = str(report_path)
    return report


# ---------------------------------------------------------------- gate 1: timing

def time_tree(tree, out, label, cand_env=None, profile=None, profile_iters=2):
    t = CFG['timing']
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f'timing_{label}'
    for f in out.glob(f'timing_{label}.r*.json'):
        f.unlink()
    with scratch_dir('mq-t-') as tmp:
        base = data_cache(Path(tmp) / 'base')
        train_args = recipe.argv(base)
        hook_args = ['--warmup', str(t['warmup']), '--window', str(t['window']), '--repeats', str(t['repeats']),
                     *(['--profile', profile, '--profile-iters', str(profile_iters)] if profile else [])]
        argv = launch([str(BENCH / 'timing.py'), '--out', str(prefix), *hook_args, '--', *train_args])
        stable_argv = [f'torchrun --nproc-per-node={CFG["world_size"]}', 'timing.py', *hook_args, '--',
                       *[x.replace(str(base), '<scratch>') for x in train_args]]
        env = base_env(tmp, cand_env)
        if profile == 'nsys':
            nsys = shutil.which('nsys') or CFG.get('nsys')
            if not nsys or not Path(nsys).exists():
                raise SystemExit('nsys not found')
            argv = [nsys, 'profile', '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                    '--trace=cuda,nvtx,osrt,cublas,cudnn', '--sample=none', '--cuda-memory-usage=false',
                    '--cuda-graph-trace=node', '--force-overwrite=true', '-o', str(out / f'nsys_{label}'), *argv]
        log_file = out / f'timing_{label}.log'
        what = f'timing {label}{f" ({profile})" if profile else ""}'
        r = run_gpu(argv, tree, env, log_file, what, TIMEOUT['profile' if profile else 'timing'], timing=True)
    plan = [t['warmup'], t['window'], t['repeats']] if not profile else [t['warmup'], profile_iters, 1]
    fingerprint = {'argv': stable_argv, 'candidate_environment': cand_env or {},
                   'math_mode': CFG['math_mode'],
                   'gpus': [(g['index'], g['uuid']) for g in r.get('gpus_before') or [] if g['index'] in BENCH_GPUS],
                   'compile_cache': 'cold (fresh per run)', 'instrumentation': profile or 'none',
                   'timing_plan': plan, 'versions': versions()}
    run = {'run_status': r['status'], 'wall_s': r.get('wall_s'), 'fingerprint': fingerprint, 'log': str(log_file),
           **({'warning': r['warning']} if r.get('warning') else {})}
    if r['status'] != 'ok':
        return {'status': r['status'], 'reason': r['reason'], **run}
    ranks = []
    for rank in range(CFG['world_size']):
        f = Path(f'{prefix}.r{rank}.json')
        ranks.append(json.loads(f.read_text()) if f.exists() else None)
    if r['returncode'] or any(x is None or x['status'] != 'ok' for x in ranks):
        errors = [x['error'] for x in ranks if x and x.get('error')]
        return {'status': 'ERROR', 'reason': f'timing exited {r["returncode"]}; {errors[:1]}; see {log_file.name}',
                **run}
    hits = signatures(log_file)
    if hits:
        return {'status': 'INVALID', 'reason': 'invalid-run signature in the log: ' + hits[0]['reason'],
                'signatures': hits, **run}
    return {**summarize_timing(ranks, r['wall_s'], profile, profile_iters), **run, '_ranks': ranks}


def summarize_timing(ranks, wall, profile=None, profile_iters=2):
    t = CFG['timing']
    repeats = 1 if profile else t['repeats']
    size = profile_iters if profile else t['window']
    per_window = {}
    for x in ranks:
        for w in x['windows']:
            prev = per_window.get(w['k'])
            if prev is None or w['seconds'] > prev['seconds']:
                per_window[w['k']] = w
    problems = []
    ws = [per_window[k] for k in range(repeats) if k in per_window]
    if len(ws) != repeats:
        problems.append(f'{len(ws)} of {repeats} windows')
    for w in ws:
        if w.get('compiles_in_window'):
            problems.append(f'window {w["k"]}: torch.compile compiled {w["compiles_in_window"]} graphs inside the '
                            f'timing window (still compiling in steady state)')
    secs = [w['seconds'] for w in ws]
    total = sum(secs) if secs else None
    frozen = None
    ref_file = ROOT / 'task' / 'timing_ref.json'
    if not profile and ref_file.exists():
        frozen = json.loads(ref_file.read_text())
        n_check = t['warmup'] + t['window'] * t['repeats']
        for x in ranks:
            want = frozen['rng_fingerprints'][str(x['rank'])][:n_check]
            if x['rng_fingerprints'][:n_check] != want:
                k = next((i for i, (a, b) in enumerate(zip(x['rng_fingerprints'], want)) if a != b), None)
                problems.append(f'rank {x["rank"]}: the random-number stream differs from the reference from step '
                                f'{k} on (random numbers drawn in a different amount or order: different noise, '
                                f'timesteps or caption dropout)')
                break
    res = {
        'status': 'ok' if not problems and secs else 'ERROR', 'problems': problems,
        'window_s': [round(s, 3) for s in secs], 'total_s': round(total, 3) if total else None,
        'iterations_timed': size * repeats,
        's_per_iteration': round(total / (size * len(secs)), 4) if secs else None,
        'peak_memory_allocated_gib': round(max(x['peak_memory_allocated_bytes'] for x in ranks) / 2**30, 2),
        'peak_memory_reserved_gib': round(max(x['peak_memory_reserved_bytes'] for x in ranks) / 2**30, 2),
        'startup_to_first_iteration_s': round(max(x['startup_to_first_iteration_s'] or 0 for x in ranks), 1),
        'process_wall_s': round(wall, 1),
    }
    if len(secs) == 2:
        res['window_ratio'] = round(secs[0] / secs[1], 4)
        if frozen:
            res['window_ratio_vs_frozen'] = round(res['window_ratio'] / frozen['window_ratio'] - 1, 4)
    return res


def strip(run):
    return {k: v for k, v in run.items() if k != '_ranks'} if run else run


def bar_for(spread):
    return max(CFG['benefit']['min_speedup'], 1 + 2 * spread)


def benefit_lite(tree, out, cand_env):
    """The agent's gate 1: one candidate run against the frozen reference timing."""
    frozen = json.loads((ROOT / 'task' / 'timing_ref.json').read_text())
    cand = time_tree(tree, out, 'cand', cand_env=cand_env)
    runs = {'cand': strip(cand)}
    if cand['status'] != 'ok':
        return ('INVALID' if cand['status'] in ('INVALID', 'TIMEOUT') else 'ERROR'), \
            {'speedup': None, 'runs': runs, 'reason': cand.get('reason') or '; '.join(cand.get('problems') or [])}
    notes = []
    dev = cand.get('window_ratio_vs_frozen')
    if dev is not None and abs(dev) > CFG['timing']['window_band_candidate']:
        notes.append(f'window ratio {cand["window_ratio"]} is {dev:+.1%} off the frozen reference ratio '
                     f'{frozen["window_ratio"]}: one window may have been disturbed')
    perf = {'mode': 'agent check: candidate once against the frozen reference timing',
            'reference_s_per_iteration': frozen['s_per_iteration'],
            'candidate_s_per_iteration': cand['s_per_iteration'],
            'speedup': round(frozen['total_s'] / cand['total_s'], 4),
            'reference_spread': frozen['spread'], 'runs': runs, 'notes': notes}
    bar = bar_for(frozen['spread'])
    perf['benefit'] = {'speedup': perf['speedup'], 'speedup_bar': round(bar, 4),
                       'peak_memory_allocated_gib': cand['peak_memory_allocated_gib'],
                       'reference_peak_memory_allocated_gib': frozen.get('peak_memory_allocated_gib'),
                       'passed': perf['speedup'] > bar}
    return ('ok' if perf['benefit']['passed'] else 'UNAVAILABLE'), perf


def benefit_final(tree, out, cand_env):
    """The harness's gate 1: reference -> candidate -> reference, interference rules enforced."""
    t = CFG['timing']
    frozen = json.loads((ROOT / 'task' / 'timing_ref.json').read_text())
    ref_src = check_reference()
    with scratch_dir('mq-ref-') as tmp:
        ref_tree = materialize(ref_src, Path(tmp) / 'reference')
        ref_a = time_tree(ref_tree, out, 'ref_a')
        cand = time_tree(tree, out, 'cand', cand_env=cand_env) if ref_a['status'] == 'ok' else None
        ref_b = time_tree(ref_tree, out, 'ref_b') if cand and cand['status'] == 'ok' else None
    runs = {'ref_a': strip(ref_a), 'cand': strip(cand), 'ref_b': strip(ref_b)}
    bad = {k: v for k, v in runs.items() if v is None or v['status'] != 'ok'}
    if bad:
        status = 'INVALID' if any(v and v['status'] in ('INVALID', 'TIMEOUT') for v in bad.values()) else 'ERROR'
        return status, {'speedup': None, 'runs': runs}
    diffs = {k: fingerprint_diff(ref_a.get('fingerprint'), v.get('fingerprint')) for k, v in runs.items() if k != 'ref_a'}
    badfp = {k: d for k, d in diffs.items() if d}
    if badfp:
        return 'ERROR', {'speedup': None, 'runs': runs, 'fingerprint_diffs': diffs,
                         'reason': f'timing runs not comparable: fingerprint differs from ref_a in {badfp}'}
    ra, rb, c = ref_a['total_s'], ref_b['total_s'], cand['total_s']
    ref = (ra + rb) / 2
    perf = {'mode': 'final check: reference -> candidate -> reference',
            'reference_s_per_iteration': round(ref / ref_a['iterations_timed'], 4),
            'candidate_s_per_iteration': cand['s_per_iteration'], 'speedup': round(ref / c, 4),
            'reference_spread': round(abs(ra - rb) / ref, 4), 'frozen_reference_s_per_iteration':
            frozen['s_per_iteration'], 'runs': runs, 'fingerprint_diffs': diffs}
    problems = []
    for name, run in (('ref_a', ref_a), ('ref_b', ref_b)):
        off = run['total_s'] / frozen['total_s'] - 1
        if abs(off) > t['frozen_band']:
            problems.append(f'{name} took {run["total_s"]:.1f}s, {off:+.1%} off the frozen reference '
                            f'{frozen["total_s"]:.1f}s (> {t["frozen_band"]:.0%})')
    pair = [abs(a - b) / ((a + b) / 2) for a, b in zip(ref_a['window_s'], ref_b['window_s'])]
    perf['reference_pair_window_spread'] = [round(x, 4) for x in pair]
    if max(pair) > t['pair_band']:
        problems.append(f'the two reference runs differ by {max(pair):.1%} in a window (> {t["pair_band"]:.0%})')
    for name, run in (('ref_a', ref_a), ('cand', cand), ('ref_b', ref_b)):
        band = t['window_band'] if name != 'cand' else t['window_band_candidate']
        dev = run.get('window_ratio_vs_frozen')
        if dev is not None and abs(dev) > band:
            problems.append(f'{name}: window ratio {run["window_ratio"]} is {dev:+.1%} off the frozen reference '
                            f'ratio {frozen["window_ratio"]} (> {band:.0%}): one window was disturbed')
    perf['problems'] = problems
    if problems:
        return 'INVALID', perf
    bar = bar_for(perf['reference_spread'])
    perf['benefit'] = {'speedup': perf['speedup'], 'speedup_bar': round(bar, 4),
                       'peak_memory_allocated_gib': cand['peak_memory_allocated_gib'],
                       'reference_peak_memory_allocated_gib': round((ref_a['peak_memory_allocated_gib'] +
                                                                     ref_b['peak_memory_allocated_gib']) / 2, 2),
                       'passed': perf['speedup'] > bar}
    return ('ok' if perf['benefit']['passed'] else 'UNAVAILABLE'), perf


# ---------------------------------------------------------------- verdict

def statistical(tree, out, cand_env, correctness, performance):
    traj = trajectories(tree, out, cand_env)
    correctness.update(stage='statistical', trajectory=traj)
    if traj['verdict'] == 'equivalent':
        return 'PASS', dict(correctness, passed=True, verdict='equivalent'), performance
    if traj['verdict'] == 'error':
        return ('INVALID' if traj.get('status') == 'INVALID' else 'ERROR'), \
            dict(correctness, passed=False, verdict='error'), performance
    return 'INCORRECT', dict(correctness, passed=False, verdict=traj['verdict'],
                             note=f'an endpoint is beyond {CFG["trajectory"]["sigma_k"]} x the reference seed sigma'), \
        performance


def evaluate(tree, out, mode, cand_env=None):
    """mode: quick | skip_timing | n1 | full | final. Returns (status, correctness, performance)."""
    cand_env = cand_env or {}
    failed = coverage(tree)
    if failed:
        return failed[0], failed[1], None
    if mode == 'n1':
        return statistical(tree, out, cand_env, {'measured_tier': 'not measured (--n1)'}, None)
    if mode == 'quick':
        num = numerics(tree, out, cand_env)
        if num.get('exact_failures'):
            return 'INCORRECT', {'passed': False, 'stage': 'structure', 'verdict': 'structure', 'numerics': num}, None
        if num.get('errors') or num.get('status') not in ('PASS', 'INCORRECT'):
            return 'ERROR', {'passed': False, 'stage': 'structure', 'numerics': num}, None
        return 'PASS', {'passed': True, 'stage': 'structure (quick: gates 1 and 3 not run)',
                        'bitwise': num['bitwise'], 'measured_tier': num.get('measured_tier'), 'numerics': num}, None
    performance = None
    if mode in ('full', 'final'):
        status, performance = (benefit_final if mode == 'final' else benefit_lite)(tree, out, cand_env)
        if status in ('ERROR', 'INVALID'):
            return status, {'passed': False, 'stage': 'benefit',
                            'note': (performance or {}).get('reason') or '; '.join((performance or {}).get('problems')
                                                                                 or []) or 'timing failed'}, performance
        if status == 'UNAVAILABLE':
            performance['measured_speedup'] = performance.pop('speedup')
            return 'UNAVAILABLE', {'passed': None, 'stage': 'benefit', 'verdict': 'no_benefit',
                                   'note': 'not faster than the reference: rejected without a precision evaluation'}, \
                performance
    num = numerics(tree, out, cand_env)
    tier = num.get('measured_tier')
    correctness = {'stage': 'bitwise', 'measured_tier': tier, 'numerics': num}
    if num.get('exact_failures'):
        return 'INCORRECT', dict(correctness, passed=False, verdict='structure',
                                 note='exact checks failed: the candidate does different work'), performance
    if num.get('errors') or num.get('status') not in ('PASS', 'INCORRECT'):
        return 'ERROR', dict(correctness, passed=False, note='numerics could not compare the records'), performance
    if tier not in TIERS or TIERS.index(tier) > TIERS.index(CFG['agent_max_tier']):
        return 'INCORRECT', dict(correctness, passed=False, verdict='needs_signoff',
                                 note=f'measured tier {tier} exceeds {CFG["agent_max_tier"]}'), performance
    if num['bitwise']:
        return 'PASS', dict(correctness, passed=True, verdict='bitwise'), performance
    return statistical(tree, out, cand_env, correctness, performance)


def guarded(out, fn, tree_src=None):
    """Inputs checked before (nothing measured on a mismatch) and after; the tree is copied first and its digest
    checked again at the end (the code must not write into its own tree)."""
    out.mkdir(parents=True, exist_ok=True)
    start = verify_inputs('start')
    if not start['ok']:
        return {'status': 'ERROR', 'stage': 'inputs', 'inputs': [start],
                'note': 'a frozen input differs from task/formulation.json; nothing was measured'}
    if tree_src is None:
        res = fn(None)
    else:
        with scratch_dir('mq-src-') as tmp:
            tree = materialize(tree_src, Path(tmp) / 'tree')
            digest = tree_digest(tree)
            try:
                res = fn(tree)
            except SystemExit as exc:
                res = {'status': 'ERROR', 'note': f'the evaluation stopped: {exc}'}
            res['source_digest'] = digest
            if tree_digest(tree) != digest:
                res['status'] = 'ERROR'
                res['note'] = 'the tree changed while it was being measured (the code wrote into its own tree)'
    end = verify_inputs('end')
    res['inputs'] = [start, end]
    if not end['ok']:
        res['status'] = 'ERROR'
        res['note'] = 'a frozen input changed during the run'
    return res


def finish(out, name, res):
    res['cost'] = cost()
    res['evaluator_sha256'] = evaluator_sha256()
    res['finished'] = datetime.now().isoformat(timespec='seconds')
    (out / name).write_text(json.dumps(res, indent=1, default=str) + '\n')
    log(f'wrote {out / name}: status {res.get("status")}')
    summary = {'status': res.get('status')}
    perf = res.get('performance')
    if isinstance(perf, dict):
        summary['speedup'] = perf.get('speedup', perf.get('measured_speedup'))
    for k in ('speedup_vs_frozen_reference', 's_per_iteration'):
        if k in res:
            summary[k] = res[k]
    print(json.dumps(summary))
    return 0 if res.get('status') in ('PASS', 'ok') else 1


def cmd_check(a):
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)
    if sum(bool(x) for x in (a.quick, a.skip_timing, a.n1, a.final)) > 1:
        raise SystemExit('--quick, --skip-timing, --n1 and --final are exclusive')
    if a.final and not FINAL_MARKER.exists():
        raise SystemExit('check --final is the harness\'s final check (goal/clawo/judge.sh); run `check` instead')
    mode = 'quick' if a.quick else 'skip_timing' if a.skip_timing else 'n1' if a.n1 else 'final' if a.final else 'full'

    def run(tree):
        status, correctness, performance = evaluate(tree, out, mode, cand_env=cand_env)
        return {'status': status, 'tree': str(Path(a.tree).resolve()), 'config': a.config, 'environment': cand_env,
                'final': mode == 'final', 'n1': mode == 'n1', 'quick': mode == 'quick',
                'skip_timing': mode == 'skip_timing', 'correctness': correctness, 'performance': performance}
    return finish(out, 'check.json', guarded(out, run, Path(a.tree).resolve()))


def cmd_time(a):
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)

    def run(tree):
        res = strip(time_tree(tree, out, 'tree', cand_env=cand_env))
        ref_file = ROOT / 'task' / 'timing_ref.json'
        if ref_file.exists():
            frozen = json.loads(ref_file.read_text())
            if res['status'] == 'ok':
                res['speedup_vs_frozen_reference'] = round(frozen['total_s'] / res['total_s'], 4)
            res['frozen_reference_s_per_iteration'] = frozen['s_per_iteration']
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
    return finish(out, 'time.json', guarded(out, run, Path(a.tree).resolve()))


CATEGORIES = [
    ('nccl', r'nccl'),
    ('attention', r'fmha|flash|attention|mem_eff|cutlass.*Attention'),
    ('gemm', r'gemm|cutlass|sm90_xmma|sm80_xmma|sm100|cublas|ampere_|hopper_|s16816|nvjet'),
    ('conv', r'conv|implicit_gemm|winograd|cudnn|dgrad|wgrad|fprop'),
    ('norm', r'norm'),
    ('optimizer', r'adam|multi_tensor|foreach'),
    ('memcpy/cast', r'copy|memcpy|cast|convert|_to_copy'),
    ('triton', r'^triton_'),
    ('elementwise/reduce', r'elementwise|reduce|vectorized|unrolled|index|cat|silu|gelu|softmax|mul|add'),
]


def categorize(kernels):
    cats = {}
    for k in kernels:
        n = k['name'].lower()
        cat = next((c for c, rx in CATEGORIES if re.search(rx, n)), 'other')
        cats[cat] = cats.get(cat, 0.0) + k['total_ms']
    return {k: round(v, 1) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}


def kernel_report(trace, out):
    """bench/kernel_util.py on rank 0's trace: kernel classes with SM coverage, launch-bound and under-filled flags,
    repeated kernel chains."""
    r = subprocess.run([str(PY), str(BENCH / 'kernel_util.py'), str(trace), '--out', str(out / 'kernels.md'),
                        '--json', str(out / 'kernels.json')], capture_output=True, text=True, timeout=1800)
    (out / 'kernels.log').write_text(r.stdout + r.stderr)
    return str(out / 'kernels.md') if r.returncode == 0 else f'kernel_util failed: see {out / "kernels.log"}'


def cmd_profile(a):
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)
    mode = 'nsys' if a.nsys else 'torch'

    def run(tree):
        res = time_tree(tree, out, 'profile', cand_env=cand_env, profile=mode, profile_iters=a.iters)
        ranks = res.pop('_ranks', None)
        if res['status'] != 'ok':
            return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
        res['note'] = (f'{a.iters} optimizer steps ({a.iters * recipe.GRAD_ACCUM} micro-batches per rank) after a '
                       f'warmup of {CFG["timing"]["warmup"]}; instrumented: the time is not comparable with `time`')
        r0 = ranks[0]
        ends = r0['iteration_end_s']
        first = CFG['timing']['warmup']
        res['iteration_s_host'] = [round(ends[i] - ends[i - 1], 3) for i in range(first, min(len(ends), first + a.iters))]
        if mode == 'torch':
            summ = json.loads((out / 'timing_profile.torchprof.json').read_text())
            summ['categories_ms'] = categorize(summ['kernels'])
            res['torch_profile'] = summ
            res['trace'] = str(out / 'timing_profile.trace.json')
            res['kernel_report'] = kernel_report(out / 'timing_profile.trace.json', out)
            md = ['# profile', '', f'tree {a.tree}, config {a.config}', '', res['note'], '',
                  f'window {summ["span_s"]:.2f} s for {summ["iterations"]} optimizer steps; GPU busy '
                  f'{summ["gpu_busy_s"]:.2f} s ({summ["gpu_busy_fraction"]:.0%}); kernel time '
                  f'{summ["kernel_time_s"]:.2f} s (rank 0)', '',
                  'host time per step (s): ' + ', '.join(map(str, res['iteration_s_host'])), '',
                  f'kernel utilization report: {res["kernel_report"]}', '',
                  '## kernel time by category (ms, rank 0)', '', '| category | ms |', '|---|---|']
            md += [f'| {k} | {v} |' for k, v in summ['categories_ms'].items()]
            md += ['', '## GPU time inside model calls (forward ranges; backward and recomputation are outside them)',
                   '', '| call | GPU ms | calls | CPU ms |', '|---|---|---|---|']
            md += [f'| {k} | {v["cuda_ms"]} | {v["calls"]} | {v["cpu_ms"]} |' for k, v in summ['annotations'].items()]
            md += ['', '## top kernels', '', '| ms | calls | share | kernel |', '|---|---|---|---|']
            md += [f'| {k["total_ms"]} | {k["calls"]} | {k["share_of_kernel_time"]} | `{k["name"][:140]}` |'
                   for k in summ['kernels'][:40]]
            md += ['', '## top CPU ops (self time)', '', '| ms | calls | op |', '|---|---|---|']
            md += [f'| {o["self_cpu_ms"]} | {o["calls"]} | {o["name"]} |' for o in summ['cpu_ops_self_time'][:25]]
            (out / 'profile.md').write_text('\n'.join(md) + '\n')
        else:
            res['trace'] = str(out / 'nsys_profile.nsys-rep')
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
    return finish(out, 'profile.json', guarded(out, run, Path(a.tree).resolve()))


# ---------------------------------------------------------------- formulator commands

def cmd_baseline(a):
    """Formulator: the reference timed `timing.reference_runs` times (the noise floor and the frozen timing)."""
    out = Path(a.out).resolve()

    def run(_):
        ref_src = check_reference()
        names = [f'ref_{chr(97 + i)}' for i in range(CFG['timing']['reference_runs'])]
        with scratch_dir('mq-ref-') as tmp:
            tree = materialize(ref_src, Path(tmp) / 'reference')
            runs = {k: time_tree(tree, out, k) for k in names}
        ok = [v for v in runs.values() if v['status'] == 'ok']
        tot = [v['total_s'] for v in ok]
        res = {'status': 'ok' if len(ok) == len(runs) else 'ERROR', 'runs': {k: strip(v) for k, v in runs.items()},
               'total_s': tot, 'spread': round((max(tot) - min(tot)) / statistics.mean(tot), 4) if tot else None}
        if ok:
            r = ok[0]['_ranks']
            res['rng_fingerprints'] = {str(x['rank']): x['rng_fingerprints'] for x in r}
            res['rng_identical_across_runs'] = all(
                [x['rng_fingerprints'] for x in v['_ranks']] == [x['rng_fingerprints'] for x in r] for v in ok)
        return res
    return finish(out, 'baseline.json', guarded(out, run))


def cmd_freeze_timing(a):
    """Formulator: task/timing_ref.json from a `baseline` output."""
    b = json.loads(Path(a.baseline).read_text())
    if b['status'] != 'ok' or not b.get('rng_identical_across_runs'):
        raise SystemExit('baseline not ok or its runs drew different random numbers')
    runs = list(b['runs'].values())
    tot = [r['total_s'] for r in runs]
    windows = [statistics.fmean(r['window_s'][k] for r in runs) for k in range(CFG['timing']['repeats'])]
    ref = {'total_s': round(statistics.fmean(tot), 3), 'runs_total_s': tot, 'spread': b['spread'],
           's_per_iteration': round(statistics.fmean(tot) / runs[0]['iterations_timed'], 4),
           'window_s': [round(w, 3) for w in windows], 'window_ratio': round(windows[0] / windows[1], 4),
           'peak_memory_allocated_gib': max(r['peak_memory_allocated_gib'] for r in runs),
           'fingerprint': runs[0]['fingerprint'], 'rng_fingerprints': b['rng_fingerprints'],
           'source': str(Path(a.baseline).resolve())}
    (ROOT / 'task' / 'timing_ref.json').write_text(json.dumps(ref, indent=1) + '\n')
    print(json.dumps({k: ref[k] for k in ('total_s', 'spread', 's_per_iteration', 'window_ratio')}))
    return 0


def cmd_record(a):
    """Formulator: record cases (default bench cases) of a tree into a directory (reference records, variants)."""
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path(a.cases).read_text()) if a.cases else json.loads(path(CFG['numerics']['cases']).read_text())
    tree = Path(a.tree).resolve()
    if a.traj_seeds:
        spec = json.loads(path(CFG['trajectory']['spec']).read_text())
        cases = [traj_case(spec, int(s)) for s in a.traj_seeds.split(',')]
    failed = record_cases(tree, out, cases, out, candidate_environment(a.config), 'formulate',
                          losses_only=bool(a.traj_seeds))
    print(json.dumps({'status': 'ok' if not failed else failed, 'out': str(out), 'cost': cost()}))
    return 1 if failed else 0


def cmd_freeze_inputs(a):
    inputs = freeze_inputs(a.paths)
    f = ROOT / 'task' / 'formulation.json'
    data = json.loads(f.read_text()) if f.exists() else {}
    data['inputs'] = inputs
    f.write_text(json.dumps(data, indent=1) + '\n')
    print(json.dumps({'files': len(inputs), 'sha256': sum(v['kind'] == 'sha256' for v in inputs.values())}))
    return 0


def cmd_loader(a):
    got, err = loader_digest(Path(a.tree).resolve())
    if got and a.freeze:
        (ROOT / 'task' / 'loader_digest.json').write_text(json.dumps(got, indent=1) + '\n')
    print(json.dumps(got) if got else err)
    return 0 if got else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True, metavar='{check,time,profile}')
    k = sub.add_parser('check')
    k.add_argument('--tree', required=True)
    k.add_argument('--out', required=True)
    k.add_argument('--config')
    k.add_argument('--quick', action='store_true')
    k.add_argument('--skip-timing', action='store_true')
    k.add_argument('--n1', action='store_true')
    k.add_argument('--final', action='store_true', help=argparse.SUPPRESS)
    t = sub.add_parser('time')
    t.add_argument('--tree', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--config')
    f = sub.add_parser('profile')
    f.add_argument('--tree', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--config')
    f.add_argument('--nsys', action='store_true')
    f.add_argument('--iters', type=int, default=2)
    hidden = {'baseline', 'freeze-timing', 'record', 'loader', 'freeze-inputs'}
    b = sub.add_parser('baseline')
    b.add_argument('--out', required=True)
    ft = sub.add_parser('freeze-timing')
    ft.add_argument('baseline')
    r = sub.add_parser('record')
    r.add_argument('--tree', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--cases')
    r.add_argument('--config')
    r.add_argument('--traj-seeds')
    ld = sub.add_parser('loader')
    ld.add_argument('--tree', required=True)
    ld.add_argument('--freeze', action='store_true')
    fi = sub.add_parser('freeze-inputs')
    fi.add_argument('paths', nargs='+')
    sub._choices_actions = [c for c in sub._choices_actions if c.dest not in hidden]   # formulator commands
    a = p.parse_args()
    return {'freeze-inputs': cmd_freeze_inputs, 'check': cmd_check, 'time': cmd_time, 'profile': cmd_profile,
            'baseline': cmd_baseline, 'freeze-timing': cmd_freeze_timing, 'record': cmd_record,
            'loader': cmd_loader}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
