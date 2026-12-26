"""Fixed-size alternatives and the 256 subsets of the development optimum."""
import numpy as np

from cutset import SITES, BUDGET, mask, ROLES, SHAPE
from settings import snapshot


def optimize(costs, allowed):
    """Find the best allowed subset of four or eight across all blocks."""
    valid = (~allowed).reshape(-1, 4).astype('i8') @ (1 << np.arange(4))
    step = np.full((16, 9), np.inf)
    prev = np.full(9, np.inf)
    prev[0] = 0.
    track = []
    for i, cost in enumerate(costs):
        step.fill(np.inf)
        for j in range(16):
            if valid[i] & j:
                continue
            w = j.bit_count()
            step[j, w:] = prev[:9-w] + cost[j]
        track.append(step.argmin(0))
        prev = step.min(0)
    for width in (4, 8):
        choices = np.zeros(SITES, 'u1')
        rem = width
        for i in reversed(range(SITES)):
            choices[i] = track[i][rem]
            rem -= BUDGET[choices[i]]
        selected = mask(choices)
        assert not rem and not (selected & ~allowed).any() and selected.sum() == width
        assert np.isclose(prev[width], costs[np.arange(SITES), choices].sum())
        yield width, selected


def panels():
    spec = snapshot('cutset_dev')
    costs = np.asarray(spec['cost']).sum(0).reshape(SITES, 16)
    choices = spec['choices']
    eight = mask(choices['b8'])
    inds = np.argwhere(eight)
    assert eight.sum() == 8 and eight[16].sum() == 8
    names = [str(h)+ROLES[r] for z, h, r in inds]
    assert names == ['0U', '7R', '8T', '8U', '8R', '10U', '11T', '11U']
    plans = {}
    for j in range(256):
        panel = plans[str(j)] = np.zeros(SHAPE, bool)
        panel[tuple(inds.T)] = (j >> np.arange(8)) & 1
    z, h, p = np.indices(SHAPE)
    r7, r8 = [(z == 16) & (h == k) & (p == 3) for k in (7, 8)]
    space = {f'block{k}': z == k for k in range(24)}
    space.update(outside=z != 16, no7=~r7, no8=~r8, neither=~(r7 | r8))
    for key, available in space.items():
        for width, selected in optimize(costs, available):
            plans[f'{key}_{width}'] = selected
            if key == 'block16':
                assert np.array_equal(selected, mask(choices[f'b{width}']))
    assert len(plans) == 312
    plans['all'] = np.ones(SHAPE, bool)
    plans['all_no78'] = ~(r7 | r8)
    plans['only16'] = z == 16
    plans['only78'] = (p != 3) | r7 | r8
    plans['drop16'] = z != 16
    return plans, names


def which(use):
    return [[int(z), int(h), ROLES[p]] for z, h, p in np.argwhere(use)]
