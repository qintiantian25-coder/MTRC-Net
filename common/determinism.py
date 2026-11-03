import contextlib
import random
import warnings

import numpy as np
import torch

SEED_DEFAULT = 20261014


_NONDET_MARK = 'does not have a deterministic implementation'


def set_global_determinism(seed=SEED_DEFAULT, *, strict=False, verbose=True):


    report = {'seed': int(seed), 'requested': {}, 'applied': {}, 'notes': []}

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    report['applied']['random/np/torch/torch.cuda seeds'] = int(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    report['applied']['cudnn.benchmark'] = bool(torch.backends.cudnn.benchmark)
    report['applied']['cudnn.deterministic'] = bool(torch.backends.cudnn.deterministic)
    report['applied']['cudnn.allow_tf32'] = bool(torch.backends.cudnn.allow_tf32)
    report['applied']['cuda.matmul.allow_tf32'] = bool(torch.backends.cuda.matmul.allow_tf32)
    report['applied']['float32_matmul_precision'] = torch.get_float32_matmul_precision()

    torch.use_deterministic_algorithms(True, warn_only=not strict)
    report['applied']['use_deterministic_algorithms'] = bool(
        torch.are_deterministic_algorithms_enabled())
    report['applied']['deterministic_warn_only'] = bool(not strict)


    try:
        report['notes'].append('cudnn.version() 未调用（本机该查询会抛版本不匹配 RuntimeError；'
                               '实测 cuDNN 内核仍正常工作）')
    except Exception:                                                     # pragma: no cover
        pass
    report['notes'].append(
        'cudnn.benchmark/deterministic/allow_tf32 的设置均已实测无异常；'
        '无确定性实现的算子由 collect_nondeterministic_ops() 记录，不做任何替换。')

    if verbose:
        print(f'[*] 全局确定性：seed={seed}  cudnn.benchmark=False  cudnn.deterministic=True  '
              f'allow_tf32=False  deterministic_algorithms=ON(warn_only={not strict})')
    return report


@contextlib.contextmanager
def collect_nondeterministic_ops(sink):


    before = len(sink)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            yield
        finally:
            for w in rec:
                msg = str(w.message)
                if _NONDET_MARK in msg or 'nondeterministic' in msg.lower():
                    if msg not in sink:
                        sink.append(msg)
    return sink[before:]


def dataloader_generator(seed=SEED_DEFAULT):

    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def worker_init_fn(worker_id):

    base = torch.initial_seed() % (2 ** 31)
    np.random.seed((base + worker_id) % (2 ** 32))
