import cv2
import numpy as np
import skfmm
import skimage
from numpy import ma


def get_mask(sx, sy, scale, step_size):
    size = int(step_size // scale) * 2 + 1
    mask = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            if ((i + 0.5) - (size // 2 + sx)) ** 2 + \
               ((j + 0.5) - (size // 2 + sy)) ** 2 <= \
                    step_size ** 2 \
               and ((i + 0.5) - (size // 2 + sx)) ** 2 + \
               ((j + 0.5) - (size // 2 + sy)) ** 2 > \
                    (step_size - 1) ** 2:
                mask[i, j] = 1

    mask[size // 2, size // 2] = 1
    return mask


def get_dist(sx, sy, scale, step_size):
    size = int(step_size // scale) * 2 + 1
    mask = np.zeros((size, size)) + 1e-10
    for i in range(size):
        for j in range(size):
            if ((i + 0.5) - (size // 2 + sx)) ** 2 + \
               ((j + 0.5) - (size // 2 + sy)) ** 2 <= \
                    step_size ** 2:
                mask[i, j] = max(5,
                                 (((i + 0.5) - (size // 2 + sx)) ** 2 +
                                  ((j + 0.5) - (size // 2 + sy)) ** 2) ** 0.5)
    return mask


# Narrow-band march of set_multi_goal: the band reaches BAND_MARGIN cells past
# the hinted distance, and the field is kept only when the target cell lies at
# least BAND_SAFETY cells inside it.
BAND_MARGIN = 20.0
BAND_SAFETY = 10.0


class FMMPlanner():
    def __init__(self, traversible, scale=1, step_size=5, unreachable_far=False):
        self.scale = scale
        # unreachable cells get a fixed large distance instead of max + 1 (set_multi_goal)
        self.unreachable_far = unreachable_far
        self.step_size = step_size
        if scale != 1.:
            self.traversible = cv2.resize(traversible,
                                          (traversible.shape[1] // scale,
                                           traversible.shape[0] // scale),
                                          interpolation=cv2.INTER_NEAREST)
            self.traversible = np.rint(self.traversible)
        else:
            self.traversible = traversible

        self.du = int(self.step_size / (self.scale * 1.))
        self.fmm_dist = None

    def set_goal(self, goal, auto_improve=False):
        traversible_ma = ma.masked_values(self.traversible * 1, 0)
        goal_x, goal_y = int(goal[0] / (self.scale * 1.)), \
            int(goal[1] / (self.scale * 1.))

        if self.traversible[goal_x, goal_y] == 0. and auto_improve:
            goal_x, goal_y = self._find_nearest_goal([goal_x, goal_y])

        traversible_ma[goal_x, goal_y] = 0
        dd = skfmm.distance(traversible_ma, dx=1)
        dd = ma.filled(dd, np.max(dd) + 1)
        self.fmm_dist = dd
        return

    def set_multi_goal(self, goal_map, near=None, hint=None):
        """Distance-to-goal field over the traversible cells.

        With `near`, a (row, col) cell, and `hint`, a guess of the distance at
        that cell, the march first runs only out to hint + BAND_MARGIN cells
        from the goal. The fast marching method fixes cells in order of
        distance, so up to where it stops every cell has the same value as in
        the full march. The banded field is kept when `near` was reached at
        least BAND_SAFETY cells inside the band, which leaves every cell
        closer to the goal than `near` exact, and every cell beyond the band
        is filled like an unreachable one, above the value at `near`. Callers
        that read only cells closer to the goal than `near` (a descent from
        `near`, the planner's short-term goal) get the same result as with the
        full field. Otherwise the full march runs.

        Returns the distance at `near` (None if not given or unreachable).
        """
        traversible_ma = ma.masked_values(self.traversible * 1, 0)
        traversible_ma[goal_map == 1] = 0
        if near is not None:
            r, c = int(near[0]), int(near[1])
            if not (0 <= r < traversible_ma.shape[0] and 0 <= c < traversible_ma.shape[1]):
                near = None
        dd = None
        if near is not None and hint is not None and np.isfinite(hint):
            narrow = float(hint) + BAND_MARGIN
            try:
                band = skfmm.distance(traversible_ma.copy(), dx=1, narrow=narrow)
                if (not ma.getmaskarray(band)[r, c]
                        and float(band[r, c]) <= narrow - BAND_SAFETY):
                    dd = band
            except Exception:
                dd = None
        if dd is None:
            dd = skfmm.distance(traversible_ma, dx=1)
        d_near = None
        if near is not None and not ma.getmaskarray(dd)[r, c]:
            d_near = float(dd[r, c])
        fill = float(dd.shape[0] ** 2) if self.unreachable_far else np.max(dd) + 1
        dd = ma.filled(dd, fill)
        self.fmm_dist = dd
        return d_near

    def get_short_term_goal(self, state):
        scale = self.scale * 1.
        state = [x / scale for x in state]
        dx, dy = state[0] - int(state[0]), state[1] - int(state[1])
        mask = get_mask(dx, dy, scale, self.step_size)
        dist_mask = get_dist(dx, dy, scale, self.step_size)

        state = [int(x) for x in state]

        dist = np.pad(self.fmm_dist, self.du,
                      'constant', constant_values=self.fmm_dist.shape[0] ** 2)
        subset = dist[state[0]:state[0] + 2 * self.du + 1,
                      state[1]:state[1] + 2 * self.du + 1]

        assert subset.shape[0] == 2 * self.du + 1 and \
            subset.shape[1] == 2 * self.du + 1, \
            "Planning error: unexpected subset shape {}".format(subset.shape)
        
        subset *= mask
        subset += (1 - mask) * self.fmm_dist.shape[0] ** 2
        distance = subset[self.du,self.du]
        if subset[self.du, self.du] < 0.25 * 100 / 5.:  # 25cm
            stop = True
        else:
            stop = False

        subset -= subset[self.du, self.du]
        ratio1 = subset / dist_mask
        subset[ratio1 < -1.5] = 1
        

        (stg_x, stg_y) = np.unravel_index(np.argmin(subset), subset.shape)
        #print(subset[stg_x,stg_y])
        if subset[stg_x, stg_y] > -0.0001:
            replan = True
        else:
            replan = False
            
        return (stg_x + state[0] - self.du) * scale, \
               (stg_y + state[1] - self.du) * scale, distance, stop, replan

    def _find_nearest_goal(self, goal):
        traversible = skimage.morphology.binary_dilation(
            np.zeros(self.traversible.shape),
            skimage.morphology.disk(2)) != True
        traversible = traversible * 1.
        planner = FMMPlanner(traversible)
        planner.set_goal(goal)

        mask = self.traversible

        dist_map = planner.fmm_dist * mask
        dist_map[dist_map == 0] = dist_map.max()

        goal = np.unravel_index(dist_map.argmin(), dist_map.shape)

        return goal
