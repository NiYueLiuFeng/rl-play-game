"""Visual farming signals for Hou Yi on the default landscape HUD."""
import numpy as np
from PIL import Image


PLUS = [(827, 417), (884, 319), (985, 260)]
FARM = {f"upgrade{i}": [x/1170, y/540] for i, (x, y) in enumerate(PLUS, 1)}
FARM["buy"] = [144/1170, 215/540]


def plus_icon(image, x, y):
    r, g, b = image[y-11:y+12, x-11:x+12].transpose(2, 0, 1)
    mask = ((b > 140) & (b > r+40) & (g > 120)) | ((r > 210) & (g > 170) & (b < 170))
    return int(mask[9:14].mean() > .62 and mask[:, 9:14].mean() > .62 and mask.mean() < .68)


def lane_distance(image):
    # The player's green portrait ring on the minimap. Reject ambiguous matches.
    r, g, b = image[:185, :230].transpose(2, 0, 1)
    green = (g > 105) & (g > r+15) & (g > b+28)
    votes = np.zeros_like(r)
    for theta in np.arange(24) * np.pi/12:
        dx, dy = np.rint([10*np.cos(theta), 10*np.sin(theta)]).astype(int)
        votes += np.roll(green, (-dy, -dx), (0, 1))
    y, x = np.unravel_index(votes.argmax(), votes.shape)
    if votes[y, x] < 10 or not (35 <= x <= 217 and 5 <= y <= 175):
        return -1.
    votes[max(0,y-5):y+6, x-5:x+6] = 0
    if votes.max() >= 10:
        return -1.
    return float(np.hypot(x-130, y-86))


def minions(image):
    """Short enemy health bars with red fill and dark background."""
    r, g, b = image[65:390, 290:870].transpose(2, 0, 1)
    red = (r > 125) & (r > g+43) & (r > b+38) & (abs(g-b) < 35)
    line = red | ((r < 55) & (g < 55) & (b < 60))
    line[:, 1:-1] |= line[:, :-2] & line[:, 2:]
    edges = np.diff(np.pad(line.astype(np.int8), ((0,0), (1,1))), axis=1)
    ys, xs = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]
    hits = []
    for i in np.flatnonzero((ends-xs >= 30) & (ends-xs <= 41)):
        y, x = ys[i], xs[i]
        if 220 < x < 350 and 105 < y < 270:
            continue  # Avoid the controlled hero, damage indicators and effects.
        fill = red[y, x:ends[i]]
        if fill[:4].any() and fill.sum() >= 4 and np.flatnonzero(fill)[-1]+1-fill.sum() <= 3:
            hits.append((x, y))
    groups = []
    for x, y in hits:
        for group in groups:
            if abs(group[0]-x) <= 3 and y-group[1] <= 5:
                group[2] += 1
                break
        else:
            groups.append([x, y, 1])
    return min(10, sum(3 <= count <= 4 for _, _, count in groups))


def read_farm(frame):
    image = np.asarray(frame.resize((1170, 540), Image.Resampling.BILINEAR), dtype=np.int16)
    upgrades = [plus_icon(image, x, y) for x, y in PLUS]
    r, g, b = image.transpose(2, 0, 1)
    price = (r[227:240, 126:161] > 175) & (g[227:240, 126:161] > 145)
    rim = image[189:225, 119:169]
    buy = int(price.sum() > 28 and rim.std() > 34 and rim.max() > 185)
    # Ignore one-digit passive gold popups by requiring a wide gold text run.
    gold = (r > 205) & (g > 135) & (g < 225) & (b < 100)
    text = gold[208:262, 548:622]
    popup = int(any(row.sum() >= 24 and np.ptp(np.flatnonzero(row)) >= 42
                    for row in text))
    return dict(upgrades=np.array(upgrades, np.int8), buy=buy,
                lane=np.array([lane_distance(image)], np.float32),
                minions=minions(image), gold_popup=popup,
                item=(rim[::4, ::4] // 16).astype(np.uint8),
                balance=(r[232:246, 53:101] > 170).astype(np.int8))


def priority(obs, moves):
    for i in (3, 2, 1):
        name = f"upgrade{i}"
        if name in moves and obs["upgrades"][i-1]:
            return name
    if "buy" in moves and obs["buy"]:
        return "buy"
    return None


class FarmReward:
    def __init__(self):
        self.best = None
        self.arrived = False
        self.last_popup = False

    def update(self, before, name, after):
        parts = dict(upgrade=0., purchase=0., lane=0., last_hit=0.)
        if name.startswith("upgrade"):
            i = int(name[-1])-1
            if before["upgrades"][i] and (not after["upgrades"][i] or
                    (not before["ready"][i] and after["ready"][i])):
                parts["upgrade"] = .4
        if name == "buy" and before["buy"]:
            changed = np.abs(after["item"].astype(int)-before["item"]).mean() > 2
            if (changed or not after["buy"]) and np.count_nonzero(before["balance"] != after["balance"]) > 35:
                parts["purchase"] = .35
        old, new = float(before["lane"][0]), float(after["lane"][0])
        if old >= 0 and new >= 0:
            self.best = min(old, self.best if self.best is not None else old)
            if name in ("left", "right", "up", "down") and abs(new-old) <= 9 and before["bars"][0] >= .4:
                if self.best-new >= .5:
                    parts["lane"] = .04 * (self.best-new)
                if old > 28 >= new and not self.arrived:
                    parts["lane"] += .5
                    self.arrived = True
            self.best = min(self.best, new)
        if (name in ("attack", "skill1", "skill2", "skill3") and
                before["minions"] > after["minions"] and after["gold_popup"]
                and not self.last_popup and not before["gold_popup"]):
            parts["last_hit"] = .6
        self.last_popup = bool(after["gold_popup"])
        return parts
