"""MI 9 SE landscape HUD, Hou Yi default layout."""
import numpy as np
from PIL import Image


BUTTONS = {"attack": (1040, 463), "skill1": (876, 474),
           "skill2": (935, 374), "skill3": (1036, 316)}
TAPS = {name: [x / 1170, y / 540] for name, (x, y) in BUTTONS.items()}


def inspect_hud(frame):
    image = np.asarray(frame.resize((1170, 540), Image.Resampling.BILINEAR))
    ready = []
    for x, y in list(BUTTONS.values())[1:]:
        patch = image[y-24:y+20, x-24:x+24].astype(np.int16)
        r, g, b = patch.transpose(2, 0, 1)
        ready.append(int(((r > 185) & (r > b + 70) & (g > 55)).mean() > .13))
    return np.array(ready, np.int8), tower_bars(image[42:392, 245:1000])


def tower_bars(image):
    """Find an isolated 102px red or blue fill followed by black empty space."""
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    dark = (r < 35) & (g < 35) & (b < 42)
    result = np.full((2, 3), -1, np.float32)
    for side, color in enumerate(((r > 155) & (r > g+65) & (r > b+60),
                                  (b > 165) & (b > r+85) & (b > g+48))):
        # Horizontal runs, grouped vertically to reject text and thin effects.
        mask = dark | color
        mask[:, 1:-1] |= mask[:, :-2] & mask[:, 2:]
        edges = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        ys, starts = np.nonzero(edges == 1)
        ends = np.nonzero(edges == -1)[1]
        hits = []
        for i in np.flatnonzero((ends-starts >= 100) & (ends-starts <= 105)):
            y, x = ys[i], starts[i]
            line = color[y, x:ends[i]]
            filled = np.flatnonzero(line)
            if len(filled) >= 5 and filled[0] <= 2 and filled[-1]+1-len(filled) <= 3:
                hits.append((x, y, (filled[-1]+1)/len(line)))
        if len(hits) >= 4:
            points = np.array(hits)
            if np.all(np.ptp(points, axis=0) <= [3, 8, .05]):
                result[side] = np.median(points, axis=0)
    return result


class TowerReward:
    """Index 0 is enemy, 1 is friendly. Require consecutive, nearby readings."""
    def __init__(self):
        self.low = [1., 1.]
        self.last = [None, None]

    def update(self, first, second):
        reward = 0.
        for side, (a, b) in enumerate(zip(first, second)):
            if (min(a[2], b[2]) < 0 or abs(a[2]-b[2]) > .025
                    or np.linalg.norm(a[:2]-b[:2]) > 20):
                self.last[side] = None
                continue
            hp = float(max(a[2], b[2]))
            last = self.last[side]
            if last is not None and np.linalg.norm(last-b[:2]) < 95:
                loss = self.low[side] - hp
                if loss >= .02:
                    reward += (2 if side == 0 else -2) * loss
                    self.low[side] = hp
            else:
                self.low[side] = min(self.low[side], hp)
            self.last[side] = b[:2].copy()
        return reward
