"""The Bellhop reader and eigenray lookup as they were before sonar-0kor (python/gpusonar/sim/bellhop.py at be72c2b),
kept as the references the faster code is held to bit for bit (tests/python/test_bellhop_reader_speed.py)."""
import numpy as np

from gpusonar import acoustics
from gpusonar.sim.bellhop import Arrivals, BellhopError
from gpusonar.sim.propagation import EigenraySet


def read_arrivals_tokenwise(path: str, reflection_phase: str = "exp_plus_iwt") -> Arrivals:
    """Parse a Bellhop ASCII arrivals file (2-D, one source depth)."""
    from gpusonar.sim.propagation import _check_reflection_phase
    _check_reflection_phase(reflection_phase, "bellhop: reflection_phase")
    sign = -1j if reflection_phase == "legacy_d36" else 1j
    with open(path, "r", encoding="ascii") as f:
        tokens = f.read().replace("'", " ").split()
    it = iter(tokens)
    if next(it) != "2D":
        raise BellhopError("only 2-D arrivals files are supported")
    freq = float(next(it))
    n_sz = int(next(it))
    source_depths = [float(next(it)) for _ in range(n_sz)]
    n_rz = int(next(it))
    depths = np.array([float(next(it)) for _ in range(n_rz)])
    n_rr = int(next(it))
    ranges = np.array([float(next(it)) for _ in range(n_rr)])
    arr = Arrivals(freq, depths, ranges, source_depth=source_depths[0] if source_depths else None)
    next(it)                                   # largest arrival count
    for _ in range(n_rz):
        rows = {k: [] for k in ("amp", "delay", "launch", "arrive", "ns", "nb")}
        for _ in range(n_rr):
            n = int(next(it))
            vals = np.array([float(next(it)) for _ in range(8 * n)]).reshape(n, 8) if n else np.zeros((0, 8))
            # Bellhop's `.arr` phase column is already +Phi (> 0) for a sub-critical bottom bounce
            # (phase advance cos(omega (t - tau) + Phi)); in exp(+i omega t) (where delay tau carries
            # exp(-j 2 pi f tau)) that is exp(+1j * radians(vals[:, 1])) (D-272; `legacy_d36` keeps D-36's -1j).
            rows["amp"].append(vals[:, 0] * np.exp(sign * np.radians(vals[:, 1])))
            rows["delay"].append(vals[:, 2])
            rows["launch"].append(np.radians(vals[:, 4]))
            rows["arrive"].append(np.radians(vals[:, 5]))
            rows["ns"].append(vals[:, 6].astype(int))
            rows["nb"].append(vals[:, 7].astype(int))
        arr.amplitude.append(rows["amp"])
        arr.delay.append(rows["delay"])
        arr.launch_angle.append(rows["launch"])
        arr.arrival_angle.append(rows["arrive"])
        arr.n_surface.append(rows["ns"])
        arr.n_bottom.append(rows["nb"])
    return arr


def eigenrays_pointwise(self, source, points) -> EigenraySet:
    """BellhopProvider.eigenrays without ocean_3d, one point at a time (the loop before sonar-0kor)."""
    source = np.asarray(source, dtype=float)
    points = np.atleast_2d(np.asarray(points, dtype=float))
    arr = self.arrivals_for(source[2])
    c_src = self.env.speed_at(source[2])
    c_surface = self.env.speed_at(0.0)
    horiz = points[:, :2] - source[:2]
    rng = np.linalg.norm(horiz, axis=1)
    ir = np.clip(np.rint((rng - self.ranges[0]) / (self.ranges[1] - self.ranges[0])).astype(int),
                 0, len(self.ranges) - 1)
    iz = np.clip(np.rint((points[:, 2] - self.depths[0]) / (self.depths[1] - self.depths[0])).astype(int),
                 0, len(self.depths) - 1)
    s, k = len(points), self.max_arrivals
    if k is None:
        # The energy criterion, on the grid nodes these points use (flat-surface amplitudes: a rough-surface
        # loss only lowers the later ones further).
        floor, need, over = 10.0 ** (-self.arrival_floor_db / 20.0), 1, 0.0
        for a_iz, a_ir in {(int(a), int(b)) for a, b in zip(iz, ir)}:
            mag = np.sort(np.abs(arr.amplitude[a_iz][a_ir]))[::-1]
            if len(mag) == 0:
                continue
            n = int(np.sum(mag >= floor * mag[0]))
            if n > self.max_arrivals_cap:
                over = max(over, float(np.sum(mag[self.max_arrivals_cap:] ** 2) / np.sum(mag ** 2)))
            need = max(need, min(n, self.max_arrivals_cap))
        k = need if self.arrivals_used is None else max(self.arrivals_used, need)
        if over > 0.0:
            if self.truncation is None:
                import warnings
                warnings.warn(f"eigenray: arrivals were cut at the cap of {self.max_arrivals_cap} per point while more lie within "
                              f"{self.arrival_floor_db:g} dB of the strongest: {100.0 * over:.1f} % of a point's arrival energy is left out. "
                              "Raise `max_arrivals_cap`, or state `max_arrivals`", RuntimeWarning, stacklevel=3)
            self.truncation = {"arrivals": self.max_arrivals_cap, "dropped_energy": max(over, (self.truncation or {}).get("dropped_energy", 0.0))}
    self.arrivals_used = k
    out = EigenraySet(
        delay=np.zeros((s, k)), amplitude=np.zeros((s, k), dtype=complex),
        launch=np.zeros((s, k, 3)), arrival=np.zeros((s, k, 3)),
        n_surface=np.zeros((s, k), dtype=int), n_bottom=np.zeros((s, k), dtype=int),
        valid=np.zeros((s, k), dtype=bool), sound_speed=c_src)
    unit = np.divide(horiz, rng[:, None], out=np.tile([1.0, 0.0], (s, 1)), where=rng[:, None] > 0)
    if s > 0:
        if self.env.ssp_range is None:
            zp, cp = self.env.profile()
            c_pts = np.interp(points[:, 2], zp, cp)
        else:
            sr, sz, scm = self.env.section()
            jr = np.clip(np.searchsorted(sr, rng, side="right") - 1, 0, len(sr) - 2)
            wr = np.clip((rng - sr[jr]) / (sr[jr + 1] - sr[jr]), 0.0, 1.0)
            jz = np.clip(np.searchsorted(sz, points[:, 2], side="right") - 1, 0, len(sz) - 2)
            wz = np.clip((points[:, 2] - sz[jz]) / (sz[jz + 1] - sz[jz]), 0.0, 1.0)
            c0 = (1.0 - wz) * scm[jr, jz] + wz * scm[jr, jz + 1]
            c1 = (1.0 - wz) * scm[jr + 1, jz] + wz * scm[jr + 1, jz + 1]
            c_pts = (1.0 - wr) * c0 + wr * c1
    else:
        c_pts = np.empty(0, dtype=float)
    for i in range(s):
        amp = arr.amplitude[iz[i]][ir[i]]
        if len(amp) == 0:
            continue
        if self.wind_speed > 0.0:
            # Grazing angle at the surface from the launch angle by Snell's law.
            cos_s = np.clip(np.cos(arr.launch_angle[iz[i]][ir[i]]) * c_surface / c_src, -1.0, 1.0)
            loss = acoustics.surface_coherent_reflection(np.arccos(cos_s), self.wind_speed,
                                                         self.frequency, c_surface)
            amp = amp * loss ** arr.n_surface[iz[i]][ir[i]]
        ranked = np.argsort(-np.abs(amp))
        order = ranked[:k]
        if len(ranked) > k:
            self.dropped_energy = max(self.dropped_energy, float(np.sum(np.abs(amp[ranked[k:]]) ** 2) / max(np.sum(np.abs(amp) ** 2), 1e-300)))
        n = len(order)
        la, aa = arr.launch_angle[iz[i]][ir[i]][order], arr.arrival_angle[iz[i]][ir[i]][order]
        # First-order delay correction from the grid node to the actual point.
        c_pt = float(c_pts[i])
        dr = rng[i] - self.ranges[ir[i]]
        dz = points[i, 2] - self.depths[iz[i]]
        out.delay[i, :n] = arr.delay[iz[i]][ir[i]][order] + (dr * np.cos(aa) + dz * np.sin(aa)) / c_pt
        out.amplitude[i, :n] = amp[order]
        out.launch[i, :n, :2] = np.cos(la)[:, None] * unit[i]
        out.launch[i, :n, 2] = np.sin(la)
        out.arrival[i, :n, :2] = np.cos(aa)[:, None] * unit[i]
        out.arrival[i, :n, 2] = np.sin(aa)
        out.n_surface[i, :n] = arr.n_surface[iz[i]][ir[i]][order]
        out.n_bottom[i, :n] = arr.n_bottom[iz[i]][ir[i]][order]
        out.valid[i, :n] = True
    return out
