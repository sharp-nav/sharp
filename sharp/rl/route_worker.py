"""Helper processes that run one FMM job each while the caller works on
something else, so a route corridor or the planner's distance field is
computed on another core.

skfmm holds the interpreter lock while it marches, so a thread would not run
alongside the caller; a separate interpreter does. A helper loads only this
file, the corridor file and the planner module (not the rl package, whose
policy code would pull in torch), gets its inputs through a pipe, and runs the
same function on them, so the result is the same as a call in the caller's
process. A helper keeps no state between calls, so one pool per process serves
every env that process builds (the evaluation builds a new env for every
episode).

The pool has `n` slots, one helper process each. A slot is a fixed role chosen
by the caller (slot 0 the real route corridor, slot 1 the planner prefetch, and
so on); one job is in flight per slot, and a result nobody collected is read
and dropped at the next submit on that slot.

Job kinds:
  'corridor'  path_corridor_mask(*args, **kwargs); the band hint the call
              writes into kwargs['fmm_band'] is copied into the dict given to
              result().
  'field'     (trav_bool, goal_bool, near, hint, unreachable_far) ->
              (fmm_dist, d_near): the planner's FMMPlanner.set_multi_goal on
              the 0/1 maps, see _field_job.

    pool = shared_pool(2)
    pool.submit(0, 'corridor', obst, expl, start, goal, coll, vis, selem,
                return_route=True, fmm_band=band)
    pool.submit(1, 'field', trav_bool, goal_bool, near, hint, far)
    ...                                   # other work in the caller
    corridor, route = pool.result(0, band)
    fmm_dist, d_near = pool.result(1)

Every failure of a helper (a dead process, an exception in the job) surfaces
as an exception from submit() or result(), so the caller can run the same
function in its own process and get the same result.
"""
from __future__ import annotations

import atexit
import os
import pickle
import subprocess
import sys

_PROTO = pickle.HIGHEST_PROTOCOL
_HERE = os.path.dirname(os.path.abspath(__file__))
# Load this file as a plain module and serve, without importing the rl package.
_BOOT = ('import importlib.util, sys; '
         's = importlib.util.spec_from_file_location("route_worker", sys.argv[1]); '
         'm = importlib.util.module_from_spec(s); s.loader.exec_module(m); m._serve()')


def _load(name: str, path: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SHARED = None


def shared_pool(n: int = 1) -> 'Pool':
    """The pool of this process with at least `n` slots, started on first use.
    A pool inherited through a fork belongs to the parent and is not reused;
    a slot whose helper has exited is started again."""
    global _SHARED
    p = _SHARED
    if p is None or p._pid != os.getpid() or p.closed:
        p = _SHARED = Pool(n)
        atexit.register(p.close)
    else:
        p.grow(n)
        p.revive()
    return p


def drop_shared_pool() -> None:
    """Stop the pool of this process; the next shared_pool() starts a new one."""
    global _SHARED
    if _SHARED is not None and _SHARED._pid == os.getpid():
        _SHARED.close()
    _SHARED = None


class _Helper:
    """One helper process and its pipes."""

    def __init__(self):
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(p for p in sys.path if p)
        self.proc = subprocess.Popen(
            [sys.executable, '-c', _BOOT, os.path.join(_HERE, 'route_worker.py')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.pending = False

    def alive(self) -> bool:
        return self.proc.poll() is None

    def send(self, msg) -> None:
        pickle.dump(msg, self.proc.stdin, protocol=_PROTO)
        self.proc.stdin.flush()
        self.pending = True

    def recv(self):
        self.pending = False
        return pickle.load(self.proc.stdout)

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


class Pool:
    def __init__(self, n: int = 1):
        self._pid = os.getpid()
        self._slots = []
        self.closed = False
        self.grow(n)

    def __len__(self) -> int:
        return len(self._slots)

    def grow(self, n: int) -> None:
        """Add helpers until the pool has at least `n` slots."""
        while len(self._slots) < n:
            self._slots.append(_Helper())

    def revive(self) -> None:
        """Start a new helper in every slot whose process has exited."""
        for i, h in enumerate(self._slots):
            if not h.alive():
                h.close()
                self._slots[i] = _Helper()

    def _slot(self, slot: int) -> _Helper:
        if self.closed:
            raise RuntimeError('route worker pool is closed')
        if not 0 <= slot < len(self._slots):
            raise IndexError('route worker pool has no slot %d' % slot)
        return self._slots[slot]

    def submit(self, slot: int, kind: str, *args, **kwargs) -> None:
        """Send one job to `slot`. A result nobody collected (the caller
        failed between submit and result) is read and dropped first."""
        h = self._slot(slot)
        if h.pending:
            h.recv()
        h.send((kind, args, kwargs))

    def result(self, slot: int, fmm_band: dict | None = None):
        """Wait for the job of `slot`; a corridor job's band hint goes into
        `fmm_band`."""
        h = self._slot(slot)
        if not h.pending:
            raise RuntimeError('route worker pool: no job pending on slot %d' % slot)
        ok, out, band = h.recv()
        if not ok:
            raise RuntimeError('route worker: ' + out)
        if fmm_band is not None and band is not None:
            fmm_band.clear()
            fmm_band.update(band)
        return out

    def pending(self, slot: int) -> bool:
        """Whether a job on `slot` is still to be collected."""
        if self.closed or not 0 <= slot < len(self._slots):
            return False
        return self._slots[slot].pending

    def close(self) -> None:
        """Stop every helper. A pool inherited through a fork is left to the
        parent."""
        if self.closed or self._pid != os.getpid():
            return
        self.closed = True
        for h in self._slots:
            h.close()


# ---- single-slot view, the interface of the first version of this module ----

_SHARED_WORKER = None


def shared_worker() -> 'RouteWorker':
    """Slot 0 of the shared pool as a corridor worker (the same object on
    every call while the pool lives)."""
    global _SHARED_WORKER
    p = shared_pool(1)
    w = _SHARED_WORKER
    if w is None or w.pool is not p:
        w = _SHARED_WORKER = RouteWorker(p, 0)
    return w


def drop_shared_worker() -> None:
    """Stop the shared pool (every slot); the next shared_worker() or
    shared_pool() starts a new one."""
    drop_shared_pool()


class RouteWorker:
    """One slot of a pool, running corridor jobs only:

        w.submit(obst, expl, start, goal, coll, vis, selem, return_route=True, fmm_band=band)
        corridor, route = w.result(band)
    """

    def __init__(self, pool: Pool | None = None, slot: int = 0):
        self.pool = pool if pool is not None else Pool(1)
        self.slot = slot
        self._pid = self.pool._pid

    @property
    def _proc(self):
        return self.pool._slots[self.slot].proc

    def submit(self, *args, **kwargs) -> None:
        self.pool.submit(self.slot, 'corridor', *args, **kwargs)

    def result(self, fmm_band: dict | None = None):
        return self.pool.result(self.slot, fmm_band)

    def pending(self) -> bool:
        return self.pool.pending(self.slot)

    def close(self) -> None:
        self.pool.close()


# ---- helper side ----

def _field_job(trav_bool, goal_bool, near=None, hint=None, unreachable_far=False):
    """The planner's distance field: FMMPlanner.set_multi_goal on the padded
    0/1 traversibility and goal maps, as _get_stg runs it. Returns the field
    and the distance at `near` (None without a band)."""
    import numpy as np
    from sharp.agent.utils.fmm_planner import FMMPlanner
    p = FMMPlanner(np.asarray(trav_bool, dtype=bool).astype(np.float64),
                   unreachable_far=unreachable_far)
    d_near = p.set_multi_goal(np.asarray(goal_bool, dtype=bool).astype(np.float64),
                              near=near, hint=hint)
    return p.fmm_dist, d_near


def _serve() -> None:
    inp = sys.stdin.buffer
    out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)                 # stray prints go to stderr, not into the pipe
    root = os.path.dirname(os.path.dirname(_HERE))
    if root not in sys.path:
        sys.path.append(root)  # the sharp package, when the caller's path lacks it
    path_corridor_mask = _load('route_corridor',
                               os.path.join(_HERE, 'path_corridor.py')).path_corridor_mask
    jobs = {'corridor': path_corridor_mask, 'field': _field_job}
    while True:
        try:
            kind, args, kwargs = pickle.load(inp)
        except EOFError:
            return
        band = kwargs.get('fmm_band') if kind == 'corridor' else None
        try:
            res = (True, jobs[kind](*args, **kwargs), band)
        except Exception as e:
            res = (False, repr(e), None)
        pickle.dump(res, out, protocol=_PROTO)
        out.flush()


if __name__ == '__main__':
    _serve()
