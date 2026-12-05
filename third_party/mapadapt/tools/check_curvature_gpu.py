"""Compare the GPU change of curvature with MAP-ADAPT's shipped images and with
the exact CPU version, and time both, on demo frames.
Usage: python check_curvature_gpu.py <collection dir> <frame ids>"""
import importlib.util, sys, time
import numpy as np
from PIL import Image
from pathlib import Path
spec = importlib.util.spec_from_file_location(
    'cm', Path(__file__).resolve().parents[3] / 'sharp' / 'agent' / 'py_mapadapt' / 'cpp_mapper.py')
cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
root = sys.argv[1]
for f in [int(x) for x in sys.argv[2].split(',')]:
    d = np.array(Image.open(f'{root}/depth/frame_{f:05d}.TIFF'), dtype=np.float64)
    ref = np.array(Image.open(f'{root}/change_of_curvature_stride_2/frame_{f:05d}.TIFF'), dtype=np.float64)[::2, ::2]
    v, u = np.mgrid[0:480:2, 0:640:2]; dd = d[::2, ::2]; ok = dd > 0
    xyz = np.stack([(u - 319) * dd / 320, (v - 239) * dd / 240, dd], -1)
    q = xyz[ok]
    cm.change_of_curvature_torch(q[:512], q, 0.1)  # warm-up
    import torch; torch.cuda.synchronize()
    t = time.time(); g = np.full(ok.shape, -1.0); g[ok] = cm.change_of_curvature_torch(q, q, 0.1)
    torch.cuda.synchronize(); tg = time.time() - t
    both = (ref > 0) & (g >= 0)
    # our pipeline queries one pixel in four of this grid
    sub = np.zeros_like(ok); sub[1::2, 1::2] = True
    t = time.time(); cm.change_of_curvature_torch(xyz[ok & sub], q, 0.1); torch.cuda.synchronize(); ts = time.time() - t
    print(f'frame {f}: gpu all {tg:.2f}s, gpu quarter {ts:.2f}s, corr {np.corrcoef(ref[both], g[both])[0,1]:.6f} '
          f'max abs {np.abs(ref[both]-g[both]).max():.2e} mean abs {np.abs(ref[both]-g[both]).mean():.2e} '
          f'mask agree {((ref > 0) == (g > 0)).mean():.4f}', flush=True)

# timing breakdown on the last frame, our quarter of the queries
import torch
qq = xyz[ok & sub]
for chunk in (128, 256, 1024):
    torch.cuda.synchronize(); t = time.time()
    cm.change_of_curvature_torch(qq, q, 0.1, chunk=chunk)
    torch.cuda.synchronize(); print(f'chunk {chunk}: {time.time()-t:.3f}s', flush=True)
with torch.autograd.profiler.profile(use_cuda=True) as prof:
    cm.change_of_curvature_torch(qq, q, 0.1)
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=12))
