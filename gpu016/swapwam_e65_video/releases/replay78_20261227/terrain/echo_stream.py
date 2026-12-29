"""Standalone same-site effective return surface observer. Standard library only.
push(t, x, y, z, r) at each 5 or 10 Hz sensor tick including dropouts. t is on
one monotonic site clock. x,y,z use a site-local frame shared across launches.
z is synchronized aircraft height minus a *validated* native return r (or None).
Call finish() after a flight. Start a fresh observer for each site/day/episode.
"""
from collections import deque
from math import floor, isfinite
from statistics import median


class _Bins:
    def __init__(self):
        self.grid = {}

    def add(self, item):
        t, x, y, z = item
        self.grid.setdefault((floor(x/3), floor(y/3)), []).append(item)

    def nearest(self, x, y):
        gx, gy = floor(x/3), floor(y/3)
        best = 9.
        point = None
        for ix in range(gx-1, gx+2):
            for iy in range(gy-1, gy+2):
                for t, a, b, z in self.grid.get((ix, iy), ()):
                    d = (a-x)**2 + (b-y)**2
                    if d < best or (d == best and point and t < point[0]):
                        best, point = d, (t, z)
        return None if point is None else point[1]


class EchoStream:
    def __init__(self):
        self.clock = float('-inf')
        self.past = deque(maxlen=5)
        self._clear()

    def _clear(self):
        self.flight_start = None
        self.recent = None
        self.poses = deque()
        self.pending = deque()
        self.own = _Bins()

    def push(self, t, x, y, z, r):
        """Only prefiltered native mmwave observations may set z and r."""
        t, x, y = float(t), float(x), float(y)
        if not all(map(isfinite, (t,x,y))) or t <= self.clock:
            raise ValueError('bad position or non-increasing site time')
        if self.flight_start is None:
            self.flight_start = t
        self.clock = t
        self.poses.append((t, x, y))
        while len(self.poses)>1 and self.poses[1][0] <= t-.5+1e-8:
            self.poses.popleft()
        if z is not None and r is not None and isfinite(z) and .1 <= r <= 59.3:
            self.recent = (t, x, y, float(z))
            self.pending.append(self.recent)
        # 10 s bins, with an additional full block of holdoff.
        cutoff = self.flight_start + 10*(floor((t-self.flight_start+1e-8)/10)-1)
        while self.pending and self.pending[0][0] < cutoff-1e-8:
            self.own.add(self.pending.popleft())

    def finish(self):
        if self.flight_start is None:
            raise ValueError('empty flight')
        while self.pending:
            self.own.add(self.pending.popleft())
        self.past.append(self.own)
        self._clear()

    def predict(self, seconds=1, *, now=None):
        """Call at measurement epochs. If now is supplied it must equal the last epoch."""
        if not self.poses or seconds not in (1,2) or (now is not None and now!=self.clock):
            raise ValueError('invalid horizon or stale clock')
        t, x, y = self.poses[-1]
        age = None if self.recent is None else t-self.recent[0]
        state = 'missing' if age is None else ('fresh' if age<=1+1e-8 else 'expired')
        hold = self.recent[3] if state == 'fresh' else None
        a, ax, ay = self.poses[0]
        support = []
        ready = a<=t-.5+1e-8 and all(
            row[0]-self.poses[i][0] <= .25 for i,row in enumerate(list(self.poses)[1:]))
        if ready:
            # At 5 Hz, interpolate the -0.5 s pose from the -0.6 and -0.4 s past poses.
            b, bx, by = self.poses[1]
            w = (t-.5-a)/(b-a)
            qx = x+seconds*2*(x-ax-w*(bx-ax))
            qy = y+seconds*2*(y-ay-w*(by-ay))
            for source in (*self.past, self.own):
                z = source.nearest(qx, qy)
                if z is not None:
                    support.append(z)
        local = median(support) if support else None
        spread = max(support)-min(support) if support else None
        return dict(surface=local if support else hold,
                    source='local' if support else ('hold' if hold is not None else 'unknown'),
                    pose_ready=ready, local=local, hold=hold, hold_state=state, age=age,
                    n=len(support), spread=spread, stable=len(support)>=3 and spread<=2)
