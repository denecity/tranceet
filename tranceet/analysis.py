import json
import re
from pathlib import Path

import corner as corner_lib
import emcee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize
from scipy import stats as scipy_stats

from .mcmc import load_photometry
from .recipe import load as load_chain
from .stats import IDX, NAMES, sample_prior
from .transit import AU, K2_LONG_CADENCE, M_SUN, R_EARTH, R_SUN, TransitModel, a_from_rho

PRIOR_DRAWS = 20_000
L_STAR = 0.232            # L_sun (Venner et al. 2026)
T_EQ_EARTH = 278.3        # K, zero albedo at 1 S_earth
HZ_CONSERVATIVE_S = (1.00, 0.30)
HZ_OPTIMISTIC_S = (1.60, 0.27)
DETACHED_LOG_PROB = -50.0
MC_BATCHES = 10

PAPER_PATH = Path(__file__).resolve().parents[1] / "data" / "posteriors.csv"
PAPER_TIME_OFFSET = 4833.0  # BJD - 2450000 -> BKJD
PAPER_SUMMARY = {
    "eccentricity_prior": "circular",
    "nwalkers": 50,
    "steps": 2_000_000,
    "thin": 100,
    "median_e": 0.0,
}

CORNER_PARAMS = (
    "orbital_period [d]", "mid_transit_time", "impact_parameter",
    "ln_planet_to_star_radius_ratio", "log10_stellar_density",
    "log10_stellar_mass", "eccentricity",
)
GRID_PARAMS = (
    "orbital_period [d]", "impact_parameter",
    "planet_to_star_radius_ratio", "stellar_density [g cm^-3]",
)
COMPARE_PARAMS = (
    "orbital_period [d]", "eccentricity", "impact_parameter",
    "planet_to_star_radius_ratio", "stellar_density [g cm^-3]", "acc", "tau",
)
CONSISTENCY_PARAMS = GRID_PARAMS
DERIVED = (
    "stellar_radius [R_sun]", "semi_major_axis [AU]", "semi_major_axis_ratio",
    "orbital_inclination [deg]", "transit_duration [hr]",
    "planet_radius [R_earth]", "insolation [S_earth]",
    "equilibrium_temperature [K]",
)
MEDIANS = {
    "P_d": "orbital_period [d]", "e": "eccentricity", "b": "impact_parameter",
    "k": "planet_to_star_radius_ratio", "rho": "stellar_density [g cm^-3]",
    "TD_hr": "transit_duration [hr]", "a_AU": "semi_major_axis [AU]",
    "aR": "semi_major_axis_ratio", "inc_deg": "orbital_inclination [deg]",
    "Rp_earth": "planet_radius [R_earth]", "S_earth": "insolation [S_earth]",
    "Teq_K": "equilibrium_temperature [K]",
}
PAPER_COLUMNS = {
    "orbital_period [d]": lambda d: d["P"],
    "ln_orbital_period": lambda d: np.log(d["P"]),
    "mid_transit_time": lambda d: d["t0"] - PAPER_TIME_OFFSET,
    "impact_parameter": lambda d: d["b"],
    "planet_to_star_radius_ratio": lambda d: d["r_R"],
    "ln_planet_to_star_radius_ratio": lambda d: np.log(d["r_R"]),
    "stellar_density [g cm^-3]": lambda d: d["rho"],
    "log10_stellar_density": lambda d: np.log10(d["rho"]),
    "log10_stellar_mass": lambda d: np.log10(d["M"]),
    "limb_darkening_linear_coefficient": lambda d: d["u1"],
    "limb_darkening_quadratic_coefficient": lambda d: d["u2"],
}

_SHORT = {v: k for k, v in MEDIANS.items()}
_SEED_RE = re.compile(r"__?s(?:eed)?\d+$")
_PAPER_CACHE = {}
_PRIOR_CACHE = {}


###############################
#  derived quantities & paper ref
###############################

def _physical(P, k, b, rho, mass, e, sin_w, l_star=L_STAR):
    R_star = (3 * mass * M_SUN / (4 * np.pi * rho)) ** (1 / 3) / R_SUN
    aR = a_from_rho(P, rho)
    a_au = aR * R_star * R_SUN / AU
    root = np.sqrt(1 - e ** 2)
    r_transit = aR * root ** 2 / (1 + e * sin_w)
    speed = (2 * np.pi * aR / P) * (1 + e * sin_w) / root
    chord = 2 * np.sqrt(np.maximum((1 + k) ** 2 - b ** 2, 0.0))
    insolation = l_star / (a_au ** 2 * root)
    return {
        "stellar_radius [R_sun]": R_star,
        "semi_major_axis [AU]": a_au,
        "semi_major_axis_ratio": aR,
        "orbital_inclination [deg]": np.degrees(np.arccos(np.clip(b / r_transit, -1.0, 1.0))),
        "transit_duration [hr]": 24 * chord / speed,
        "planet_radius [R_earth]": k * R_star * R_SUN / R_EARTH,
        "insolation [S_earth]": insolation,
        "equilibrium_temperature [K]": T_EQ_EARTH * insolation ** 0.25,
    }


def with_derived(flat, circular=False):
    h = flat[:, IDX["sqrt_eccentricity_cos_periastron_argument"]]
    q = flat[:, IDX["sqrt_eccentricity_sin_periastron_argument"]]
    e = np.zeros_like(h) if circular else h * h + q * q
    sin_w = np.zeros_like(h) if circular else np.divide(q, np.sqrt(e), out=np.zeros_like(q), where=e > 0)
    w_deg = np.zeros_like(h) if circular else np.degrees(np.arctan2(q, h))

    P = np.exp(flat[:, IDX["ln_orbital_period"]])
    k = np.exp(flat[:, IDX["ln_planet_to_star_radius_ratio"]])
    b = flat[:, IDX["impact_parameter"]]
    rho = 10.0 ** flat[:, IDX["log10_stellar_density"]]
    mass = 10.0 ** flat[:, IDX["log10_stellar_mass"]]

    out = {name: flat[:, IDX[name]] for name in NAMES}
    out.update({
        "orbital_period [d]": P,
        "eccentricity": e,
        "periastron_argument [deg]": w_deg,
        "planet_to_star_radius_ratio": k,
        "stellar_density [g cm^-3]": rho,
    })
    out.update(_physical(P, k, b, rho, mass, e, sin_w))
    return out


def paper_columns(paper=True):
    if not paper:
        return {}
    if paper is True and PAPER_PATH in _PAPER_CACHE:
        return _PAPER_CACHE[PAPER_PATH]
    df = paper if isinstance(paper, pd.DataFrame) else pd.read_csv(
        PAPER_PATH if paper is True else paper, index_col=0)
    cols = {}
    for name, fn in PAPER_COLUMNS.items():
        try:
            cols[name] = np.asarray(fn(df), dtype=float)
        except KeyError:
            pass
    needed = ("ln_orbital_period", "ln_planet_to_star_radius_ratio",
              "impact_parameter", "log10_stellar_density", "log10_stellar_mass")
    if all(n in cols for n in needed):
        flat = np.zeros((len(df), len(NAMES)))
        for name in NAMES:
            if name in cols:
                flat[:, IDX[name]] = cols[name]
        for k, v in with_derived(flat, circular=True).items():
            if k in DERIVED or k == "eccentricity":
                cols[k] = v
    if paper is True:
        _PAPER_CACHE[PAPER_PATH] = cols
    return cols


def paper_summary(paper=True):
    cols = paper_columns(paper)
    row = {f"median_{k}": (float(np.median(cols[v])) if v in cols else np.nan)
           for k, v in MEDIANS.items()}
    row.update(PAPER_SUMMARY)
    return pd.Series(row, name="Venner et al.")


def prior_columns(priors, draws=PRIOR_DRAWS, rng=1, frozen=None):
    key = (json.dumps(priors, sort_keys=True), draws, rng, json.dumps(frozen or {}, sort_keys=True))
    if key not in _PRIOR_CACHE:
        circular = priors["eccentricity"]["dist"] == "circular"
        _PRIOR_CACHE[key] = with_derived(sample_prior(priors, draws, rng=rng, frozen=frozen), circular)
    return _PRIOR_CACHE[key]


###############################
#  plotting & stats helpers
###############################

def hz_radii(l_star=L_STAR):
    cons = tuple(float(np.sqrt(l_star / s)) for s in HZ_CONSERVATIVE_S)
    opt = tuple(float(np.sqrt(l_star / s)) for s in HZ_OPTIMISTIC_S)
    return cons, opt


def draw_habitable_zone(ax, l_star=L_STAR, label=True):
    cons, opt = hz_radii(l_star)
    th = np.linspace(0, 2 * np.pi, 361)
    c, s = np.cos(th), np.sin(th)
    for (r_in, r_out), alpha, name in ((opt, 0.13, "optimistic HZ"), (cons, 0.22, "conservative HZ")):
        ax.fill(np.concatenate([r_out * c, r_in * c[::-1]]),
                np.concatenate([r_out * s, r_in * s[::-1]]),
                color="tab:green", alpha=alpha, lw=0, zorder=0, label=name if label else None)
    return cons, opt


def orbit_xy(a_au, ecc, w_deg, points=361): # star at focus, observer along +x
    f = np.linspace(0, 2 * np.pi, points)
    r = a_au * (1 - ecc ** 2) / (1 + ecc * np.cos(f))
    ang = f + np.radians(w_deg) - np.pi / 2
    return r * np.cos(ang), r * np.sin(ang)


def _colors(values, cmap="viridis", log_color=None):
    vals = np.asarray(values, dtype=float)
    fin = vals[np.isfinite(vals)]
    if log_color is None:
        log_color = fin.size > 0 and fin.min() > 0 and fin.max() / fin.min() > 20
    lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    norm = (LogNorm if log_color else Normalize)(vmin=lo, vmax=hi)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    return sm.to_rgba(vals), sm


def _plot_orbits(models, colors, ax=None, hz=True, l_star=L_STAR, lw=0.8, alpha=0.75,
                 title=None, mappable=None, cbar_label=None):
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(5.6, 5.2))
    if hz:
        draw_habitable_zone(ax, l_star)
    for m, col in zip(models, colors):
        x, y = orbit_xy(m.a_au, m.ecc, m.w)
        ax.plot(x, y, color=col, lw=lw, alpha=alpha, zorder=2)
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    ax.plot([0, x1], [0, 0], color="0.3", lw=0.9, ls="--", zorder=1)
    ax.annotate("to observer", xy=(x1, 0), xytext=(-4, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=7, color="0.3")
    ax.set_xlim(x0, x1)
    ax.plot(0, 0, "o", ms=7, color="orange", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("x [AU]")
    ax.set_ylabel("y [AU]")
    if title is not None:
        ax.set_title(title, fontsize=9)
    if hz:
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    if mappable is not None:
        fig.colorbar(mappable, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def _plot_photometry(ax, t, flux, errors, sigma):
    if not errors:
        ax.plot(t, flux, "o", ms=2.6, color="0.45", label="K2 photometry", zorder=1)
        return
    err = sigma if errors is True else float(errors)
    ax.errorbar(t, flux, yerr=err, fmt="o", ms=2.6, color="0.45",
                ecolor="0.45", elinewidth=0.7, capsize=0, alpha=0.9, zorder=1,
                label=f"K2 photometry (+/-{err * 1e6:.0f} ppm)")


def _detached(log_prob, threshold=DETACHED_LOG_PROB):
    w_lp = np.median(log_prob, axis=0)
    return w_lp - np.median(w_lp) < threshold


def _median_se(grid, nbatch=MC_BATCHES): # batch-means SE of median
    steps = grid.shape[0]
    edges = np.linspace(0, steps, int(min(nbatch, steps)) + 1).astype(int)
    meds = [np.median(grid[a:b]) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    return float(np.std(meds, ddof=1) / np.sqrt(len(meds))) if len(meds) >= 2 else float("nan")


def _spec_key(spec):
    return json.dumps({k: v for k, v in spec.items() if k not in ("name", "seed")}, sort_keys=True)


def _group_label(names):
    stems = {_SEED_RE.sub("", n) for n in names}
    return stems.pop() if len(stems) == 1 else f"{sorted(names)[0]} +{len(names) - 1}"


###############################
#  single chain analysis
###############################

class chain:
    def __init__(self, chain_path, burn_fraction=0.0):
        self.chain_path = Path(chain_path)
        self.burn_fraction = burn_fraction
        self._data = None

    def load(self, reload=False):
        if reload or self._data is None:
            self._data = load_chain(self.chain_path)
        return self._data

    @property
    def spec(self):
        return self.load()["spec"]

    @property
    def circular(self):
        return self.spec["priors"]["eccentricity"]["dist"] == "circular"

    @property
    def eccentric(self):
        return not self.circular

    @property
    def kept(self):
        c = self.load()
        start = int(self.burn_fraction * c["chain"].shape[0])
        return c["chain"][start:].astype(float), c["log_prob"][start:]

    @property
    def steps(self):
        return self.kept[0].shape[0] * self.spec["thin"]

    @property
    def noise(self):
        return float(np.median(np.exp(self.samples()[:, IDX["ln_white_noise_amplitude"]])))

    def window(self, last=None, first=None, drop_detached=False):
        if last is not None and first is not None:
            raise ValueError("give last or first, not both")
        samples, log_prob = self.kept
        n_avail = samples.shape[0]
        if last is not None:
            n = int(last)
            if not 1 <= n <= n_avail:
                raise ValueError(f"last={n} out of range (1..{n_avail})")
            samples, log_prob = samples[-n:], log_prob[-n:]
        elif first is not None:
            n = int(first)
            if not 1 <= n <= n_avail:
                raise ValueError(f"first={n} out of range (1..{n_avail})")
            samples, log_prob = samples[:n], log_prob[:n]
        if drop_detached:
            thresh = DETACHED_LOG_PROB if drop_detached is True else float(drop_detached)
            keep = ~_detached(log_prob, thresh)
            if not keep.any():
                raise ValueError("all walkers detached")
            samples, log_prob = samples[:, keep], log_prob[:, keep]
        return samples, log_prob

    def samples(self, last=None, first=None, drop_detached=False):
        s, _ = self.window(last, first, drop_detached)
        return s.reshape(-1, s.shape[-1])

    def columns(self, last=None, first=None, drop_detached=False):
        return with_derived(self.samples(last, first, drop_detached), self.circular)

    def grids(self, params=None, last=None, first=None, drop_detached=False):
        s, _ = self.window(last, first, drop_detached)
        cols = with_derived(s.reshape(-1, s.shape[-1]), self.circular)
        params = list(cols if params is None else params)
        return {p: np.asarray(cols[p], dtype=float).reshape(s.shape[:2]) for p in params}

    def photometry(self, data_path=None):
        path = Path(data_path or self.load()["data"])
        if not path.is_file():
            raise FileNotFoundError(f"data file not found: {path}")
        return load_photometry(path, self.spec["window"])

    def draw(self, n=40, rng=0, last=None):
        flat = self.samples(last)
        if n is None or n >= len(flat):
            idx = np.arange(len(flat))
        else:
            idx = np.sort(np.random.default_rng(rng).choice(len(flat), n, replace=False))
        return flat[idx], idx

    def models(self, n=40, rng=0, last=None):
        rows, _ = self.draw(n, rng, last)
        return [TransitModel.from_theta(th, self.circular) for th in rows]

    def summarize(self, compare_to_paper=False):
        c, spec = self.load(), self.spec
        samples, log_prob = self.kept
        steps = samples.shape[0] * spec["thin"]
        varying = samples.reshape(-1, samples.shape[-1]).std(axis=0) > 0
        tau = float(emcee.autocorr.integrated_time(samples[:, :, varying], tol=0).max() * spec["thin"])
        last, cols = log_prob[-1], self.columns()
        row = pd.Series(dict(
            eccentricity_prior=spec["priors"]["eccentricity"]["dist"],
            seed=spec["seed"], nwalkers=spec["nwalkers"], steps=steps, thin=spec["thin"],
            acc=float(np.mean(c["acc"])), tau=tau, n_tau=steps / tau,
            max_log_prob=float(log_prob.max()),
            walker_gap=float(np.median(last) - last.min()),
            minutes=float(c["seconds"]) / 60,
            **{f"median_{k}": float(np.median(cols[v])) for k, v in MEDIANS.items()},
        ), name=spec["name"])
        if not compare_to_paper:
            return row
        paper = paper_summary(compare_to_paper)
        return pd.DataFrame({row.name: row, "Venner et al.": paper.reindex(row.index)})

    def get_params(self, params=None):
        cols = self.columns()
        params = list(cols if params is None else params)
        rows = {}
        for name in params:
            vals = cols[name]
            p16, med, p84 = np.percentile(vals, [16, 50, 84])
            rows[name] = dict(median=med, minus=med - p16, plus=p84 - med,
                              p16=p16, p84=p84, mean=vals.mean(), std=vals.std())
        return pd.DataFrame(rows).T

    def corner_plot(self, params=None, prior_draws=PRIOR_DRAWS, rng=1, prior_bins=60, **corner_kwargs):
        post = self.columns()
        if params is None:
            params = [p for p in CORNER_PARAMS if not (self.circular and p == "eccentricity")]
        params = list(params)
        fig = corner_lib.corner(np.column_stack([post[p] for p in params]), labels=params,
                                hist_kwargs=dict(density=True), **corner_kwargs)
        if not prior_draws:
            return fig
        prior = prior_columns(self.spec["priors"], prior_draws, rng, self.spec.get("frozen"))
        axes = np.array(fig.axes).reshape(len(params), len(params))
        for i, name in enumerate(params):
            ax = axes[i, i]
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            ax.hist(prior[name], bins=prior_bins, range=xlim, density=True, color="lightgrey", zorder=0)
            ax.set_xlim(xlim)
            ax.set_ylim(0, max(ylim[1], 1.05 * ax.get_ylim()[1]))
        return fig

    def plot_orbit(self, n=40, ax=None, last=None, color_by="orbital_period [d]", cmap="viridis",
                   log_color=None, hz=True, l_star=L_STAR, rng=0, colorbar=True,
                   lw=0.8, alpha=0.75, title=None):
        rows, idx = self.draw(n, rng, last)
        models = [TransitModel.from_theta(th, self.circular) for th in rows]
        colors, sm = _colors(self.columns(last)[color_by][idx], cmap, log_color)
        title = title if title is not None else f"{self.chain_path.stem.removeprefix('chain_')}: {len(models)} orbits"
        return _plot_orbits(models, colors, ax=ax, hz=hz, l_star=l_star, lw=lw, alpha=alpha,
                            title=title, mappable=sm if colorbar else None, cbar_label=color_by)

    def plot_ecc_omega(self, n=20_000, ax=None, last=None, color_by="orbital_period [d]",
                       cmap="viridis", log_color=None, rng=0, colorbar=True, s=5, alpha=0.45,
                       guide=True, title=None):
        if self.circular:
            raise ValueError(f"{self.chain_path.name} is circular (no e, omega)")
        _, idx = self.draw(n, rng, last)
        cols = self.columns(last)
        w, e = cols["periastron_argument [deg]"][idx], cols["eccentricity"][idx]
        colors, sm = _colors(cols[color_by][idx], cmap, log_color)

        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.0, 4.2))
        ax.scatter(w, e, c=colors, s=s, alpha=alpha, lw=0, rasterized=True)
        if guide:
            ax.axvline(-90, color="0.35", lw=0.9, ls="--", zorder=3)
            ax.annotate("transit at apoastron", xy=(-90, 0), xytext=(5, 5),
                        textcoords="offset points", fontsize=7, color="0.35")
            e_max = self.spec["priors"]["eccentricity"].get("e_max")
            if e_max is not None:
                ax.axhline(e_max, color="0.35", lw=0.8, ls=":", zorder=3)
        ax.set_xlim(-180, 180)
        ax.set_xticks(range(-180, 181, 45))
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"argument of periastron $\omega$ [deg]")
        ax.set_ylabel(r"eccentricity $e$")
        ax.set_title(title if title is not None else
                     f"{self.chain_path.stem.removeprefix('chain_')}: {len(idx):,} samples", fontsize=9)
        if colorbar:
            fig.colorbar(sm, ax=ax, label=color_by, fraction=0.046, pad=0.02)
        fig.tight_layout()
        return fig

    def light_curve(self, n=50, ax=None, last=None, data_path=None,
                    color_by="orbital_period [d]", cmap="viridis", log_color=None, rng=0,
                    grid=400, colorbar=True, lw=0.8, alpha=0.7, title=None, errors=True):
        t, flux = self.photometry(data_path)
        rows, idx = self.draw(n, rng, last)
        colors, sm = _colors(self.columns(last)[color_by][idx], cmap, log_color)
        fine = np.linspace(t.min(), t.max(), grid)
        ss = self.spec["supersample"]

        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.4, 4.0))
        _plot_photometry(ax, t, flux, errors, self.noise)
        for th, col in zip(rows, colors):
            m = TransitModel.from_theta(th, self.circular)
            lc = th[IDX["out_of_transit_flux"]] * m.light_curve(fine, exp_time=K2_LONG_CADENCE,
                                                                supersample_factor=ss)
            ax.plot(fine, lc, color=col, lw=lw, alpha=alpha, zorder=2)
        ax.set_xlabel("time [BKJD, d]")
        ax.set_ylabel("detrended flux")
        ax.set_title(title if title is not None else
                     f"{self.chain_path.stem.removeprefix('chain_')}: {len(rows)} light curves", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        if colorbar:
            fig.colorbar(sm, ax=ax, label=color_by, fraction=0.046, pad=0.02)
        fig.tight_layout()
        return fig

    def walker_consistency(self, params=None, threshold=DETACHED_LOG_PROB, last=None, first=None):
        samples, log_prob = self.window(last, first)
        nsteps, nwalkers = samples.shape[:2]
        params = list(CONSISTENCY_PARAMS if params is None else params)
        grids = self.grids(params, last, first)

        w_lp = np.median(log_prob, axis=0)
        moved = (np.diff(samples, axis=0) != 0).any(axis=-1).mean(axis=0) if nsteps > 1 else np.full(nwalkers, np.nan)
        acc = np.asarray(self.load()["acc"], dtype=float).ravel()
        if acc.shape != (nwalkers,):
            acc = np.full(nwalkers, np.nan)

        cols = {"detached": _detached(log_prob, threshold),
                "d_log_prob": w_lp - float(np.median(w_lp)),
                "acc": acc, "moved": moved}
        for name in params:
            g = grids[name]
            w_med = np.median(g, axis=0)
            p16, med, p84 = np.percentile(g, [16, 50, 84])
            spread = (p84 - p16) / 2
            lbl = _SHORT.get(name, name)
            cols[lbl] = w_med
            cols[f"{lbl} z"] = (w_med - med) / spread if spread > 0 else np.full(nwalkers, np.nan)
        return pd.DataFrame(cols, index=pd.RangeIndex(nwalkers, name="walker"))

    def plot_walker_consistency(self, params=None, threshold=DETACHED_LOG_PROB,
                                last=None, first=None, band=1.0, annotate=True):
        df = self.walker_consistency(params, threshold, last, first)
        labels = [_SHORT.get(n, n) for n in (CONSISTENCY_PARAMS if params is None else params)]
        det = df["detached"].to_numpy()
        colors = np.where(det, "tab:red", "0.25")

        fig, (ax_z, ax_lp) = plt.subplots(
            2, 1, figsize=(7.6, 3.5 + 0.5 * len(labels)),
            gridspec_kw=dict(height_ratios=(0.55 + 0.42 * len(labels), 1.6)))
        rng = np.random.default_rng(0)
        for row, lbl in enumerate(labels):
            z = df[f"{lbl} z"].to_numpy()
            ax_z.axhspan(row - 0.42, row + 0.42, color="0.96", zorder=0)
            ax_z.scatter(z, row + rng.uniform(-0.16, 0.16, size=z.size), s=16, c=colors, zorder=3, lw=0)
        ax_z.axvspan(-band, band, color="tab:green", alpha=0.13, zorder=1, label=f"+/-{band:g} spread")
        ax_z.axvline(0, color="0.5", lw=0.9, zorder=2)
        ax_z.set_xscale("symlog", linthresh=max(band, 1.0) * 3, linscale=1.1)
        ax_z.set_yticks(range(len(labels)))
        ax_z.set_yticklabels(labels)
        ax_z.set_ylim(-0.55, len(labels) - 0.45)
        ax_z.invert_yaxis()
        ax_z.set_xlabel("walker median - ensemble median [spreads]")
        ax_z.legend(fontsize=7, frameon=False, loc="lower right")
        ax_z.set_title(f"{self.chain_path.stem.removeprefix('chain_')}: {int(det.sum())}/{len(df)} detached", fontsize=9)

        d = df["d_log_prob"].to_numpy()
        ax_lp.scatter(df.index, d, s=18, c=colors, lw=0)
        ax_lp.axhline(0, color="0.5", lw=0.9)
        ax_lp.axhline(threshold, color="tab:red", lw=0.9, ls="--", label=f"threshold {threshold:g}")
        ax_lp.set_xlabel("walker")
        ax_lp.set_ylabel("median ln p - ensemble")
        ax_lp.legend(fontsize=7, frameon=False)
        if annotate:
            for w in np.flatnonzero(det):
                ax_lp.annotate(str(w), xy=(w, d[w]), xytext=(0, 7),
                               textcoords="offset points", ha="center", va="bottom",
                               fontsize=7, color="tab:red")
        fig.tight_layout()
        return fig


###############################
#  multi-chain run analysis
###############################

class run:
    def __init__(self, run_path, burn_fraction=0.0):
        self.run_path = Path(run_path)
        if not self.run_path.is_dir():
            raise FileNotFoundError(f"run directory not found: {self.run_path}")
        self.chains = {p.name[len("chain_"):-len(".npz")]: chain(p, burn_fraction)
                       for p in sorted(self.run_path.glob("chain_*.npz"))}
        if not self.chains:
            raise FileNotFoundError(f"no chain_*.npz in {self.run_path}")

    def _select(self, chains):
        names = list(self.chains if chains is None else chains)
        missing = [n for n in names if n not in self.chains]
        if missing:
            raise KeyError(f"unknown chain(s): {missing}")
        return names

    def prior_posterior_grid(self, params=None, prior_draws=PRIOR_DRAWS, rng=1, bins=60,
                             panel=(2.3, 1.6), compare_to_paper=False, last=None):
        params = list(CORNER_PARAMS if params is None else params)
        names = list(self.chains)
        cs = [self.chains[n] for n in names]
        posts = [c.columns(last) for c in cs]
        priors = [prior_columns(c.spec["priors"], prior_draws, rng, c.spec.get("frozen")) for c in cs]
        circ = [c.circular for c in cs]
        colors, labels = ["k"] * len(cs), ["posterior"] * len(cs)

        ref = paper_columns(compare_to_paper)
        if ref:
            names.append("Venner et al.")
            posts.append(ref)
            priors.append(None)
            circ.append(True)
            colors.append("tab:blue")
            labels.append("Venner et al.")

        n_own = len(cs)
        fig, axes = plt.subplots(len(params), len(names), squeeze=False, sharex="row", sharey="row",
                                 figsize=(panel[0] * len(names), panel[1] * len(params)))
        for j, param in enumerate(params):
            ok = [param in p and not (c and param == "eccentricity") for p, c in zip(posts, circ)]
            shown = [p[param] for p, flag in zip(posts[:n_own], ok) if flag]
            if not shown:
                shown = [p[param] for p, flag in zip(posts, ok) if flag]
            if not shown:
                for ax in axes[j]:
                    ax.axis("off")
                continue
            lo, hi = min(v.min() for v in shown), max(v.max() for v in shown)
            for i, (ax, pr, po) in enumerate(zip(axes[j], priors, posts)):
                if not ok[i]:
                    ax.axis("off")
                    continue
                if pr is not None:
                    ax.hist(pr[param], bins=bins, range=(lo, hi), density=True, color="lightgrey", label="prior")
                ax.hist(po[param], bins=bins, range=(lo, hi), density=True,
                        histtype="step", color=colors[i], lw=1.1, label=labels[i])
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
                ax.xaxis.set_major_locator(plt.MaxNLocator(4))
                ax.tick_params(labelsize=6)
                if j == 0:
                    ax.set_title(names[i], fontsize=7)
                if i == 0:
                    ax.set_ylabel(param, fontsize=7)

        seen = {}
        for ax in axes.ravel():
            for h, l in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(l, h)
        axes[0, 0].legend(seen.values(), seen.keys(), fontsize=6, frameon=False)
        fig.tight_layout()
        return fig

    def posterior_grid(self, params=None, chains=None, ncols=None, paper=True,
                       bins=60, labels=None, colors=None, panel=(3.4, 2.5)):
        params = list(GRID_PARAMS if params is None else params)
        names = self._select(chains)
        cs = [self.chains[n] for n in names]
        posts = [c.columns() for c in cs]
        labels = {**{n: n for n in names}, **(labels or {})}
        colors = list(colors) if colors else [f"C{i}" for i in range(len(names))]
        ref = paper_columns(paper)

        ncols = len(params) if ncols is None else max(1, int(ncols))
        nrows = -(-len(params) // ncols)
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(panel[0] * ncols, panel[1] * nrows))
        for ax in axes.ravel()[len(params):]:
            ax.axis("off")

        for ax, param in zip(axes.ravel(), params):
            shown = [(labels[n], p[param], col) for n, p, col, c in zip(names, posts, colors, cs)
                     if not (c.circular and param == "eccentricity")]
            if not shown:
                ax.axis("off")
                continue
            lo = min(float(v.min()) for _, v, _ in shown)
            hi = max(float(v.max()) for _, v, _ in shown)
            if param in ref:
                ax.hist(ref[param], bins=bins, range=(lo, hi), density=True,
                        color="lightgrey", label="Venner et al.", zorder=0)
            for lbl, vals, col in shown:
                ax.hist(vals, bins=bins, range=(lo, hi), density=True,
                        histtype="step", color=col, lw=1.2, label=lbl)
            ax.set_xlim(lo, hi)
            ax.set_yticks([])
            ax.set_xlabel(param, fontsize=8)
            ax.tick_params(labelsize=7)
        axes.ravel()[0].set_ylabel("posterior density", fontsize=8)
        axes.ravel()[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        return fig

    def summarize(self, chains=None, compare_to_paper=False):
        names = self._select(chains)
        df = pd.DataFrame({n: self.chains[n].summarize() for n in names}).T
        if compare_to_paper:
            paper = paper_summary(compare_to_paper).reindex(df.columns)
            df = pd.concat([df, paper.to_frame().T])
        return df

    def compare_params(self, params=None, chains=None, interval=True):
        names = self._select(chains)
        params = list(COMPARE_PARAMS if params is None else params)
        rows = {}
        for name in names:
            c = self.chains[name]
            cols, summ, row = c.columns(), None, {}
            for p in params:
                if p in cols:
                    p16, med, p84 = np.percentile(cols[p], [16, 50, 84])
                    row[p] = med
                    if interval:
                        row[f"{p} -"] = med - p16
                        row[f"{p} +"] = p84 - med
                else:
                    summ = c.summarize() if summ is None else summ
                    row[p] = summ[p]
            rows[name] = row
        return pd.DataFrame(rows).T[list(rows[names[0]])] if names else pd.DataFrame()

    def _consistency_groups(self, names, group):
        if group is False:
            return {n: [n] for n in names}
        keyed = {}
        for n in names:
            k = group(n, self.chains[n].spec) if callable(group) else _spec_key(self.chains[n].spec)
            keyed.setdefault(k, []).append(n)
        out = {}
        for k, members in keyed.items():
            lbl = k if callable(group) and isinstance(k, str) else _group_label(members)
            while lbl in out:
                lbl += "'"
            out[lbl] = members
        return out

    def _consistency_data(self, params, chains, group, nbatch, threshold):
        names = self._select(chains)
        params = list(CONSISTENCY_PARAMS if params is None else params)
        groups = self._consistency_groups(names, group)
        member_of = {n: g for g, ms in groups.items() for n in ms}

        stats = {}
        for n in names:
            c = self.chains[n]
            grids = c.grids(params)
            stats[n] = {p: (float(np.median(g)), _median_se(g, nbatch)) for p, g in grids.items()}
            stats[n]["detached"] = int(c.walker_consistency(params, threshold)["detached"].sum())

        means = {(g, p): float(np.mean([stats[m][p][0] for m in ms]))
                 for g, ms in groups.items() for p in params}

        per_chain = {}
        for n in names:
            g = member_of[n]
            row = {"group": g, "detached": stats[n]["detached"]}
            for p in params:
                med, se = stats[n][p]
                s = _SHORT.get(p, p)
                row[s] = med
                row[f"{s} se"] = se
                row[f"{s} z"] = (med - means[(g, p)]) / se if se > 0 else np.nan
            per_chain[n] = row
        df = pd.DataFrame(per_chain).T
        if names:
            df = df[list(per_chain[names[0]])]

        srows = []
        for g, ms in groups.items():
            n = len(ms)
            lo, hi = ((float(np.sqrt(scipy_stats.chi2.ppf(q, n - 1) / (n - 1))) for q in (0.025, 0.975))
                      if n > 1 else (np.nan, np.nan))
            for p in params:
                meds = np.array([stats[m][p][0] for m in ms])
                ses = np.array([stats[m][p][1] for m in ms])
                scatter = float(meds.std(ddof=1)) if n > 1 else np.nan
                pred = float(np.sqrt(np.mean(ses ** 2)))
                srows.append(dict(
                    group=g, param=_SHORT.get(p, p), n=n, mean=means[(g, p)],
                    scatter=scatter, predicted=pred,
                    ratio=scatter / pred if pred > 0 else np.nan,
                    band_lo=lo, band_hi=hi,
                    detached=sum(stats[m]["detached"] for m in ms),
                ))
        summary_df = pd.DataFrame(srows).set_index(["group", "param"])
        return df, summary_df, groups, params

    def run_consistency(self, params=None, chains=None, group=None, summary=False,
                        nbatch=MC_BATCHES, threshold=DETACHED_LOG_PROB):
        df, summary_df, _, _ = self._consistency_data(params, chains, group, nbatch, threshold)
        return summary_df if summary else df

    def plot_run_consistency(self, params=None, chains=None, group=None,
                             nbatch=MC_BATCHES, threshold=DETACHED_LOG_PROB):
        df, summary_df, groups, params = self._consistency_data(params, chains, group, nbatch, threshold)
        labels = [_SHORT.get(p, p) for p in params]
        order = list(df.index)
        x = np.arange(len(order))
        bad = df["detached"].to_numpy(dtype=float) > 0

        fig, axes = plt.subplots(len(labels), 1, sharex=True, squeeze=False,
                                 figsize=(max(6.5, 0.42 * len(order) + 2.6), 1.7 * len(labels) + 0.8))
        for ax, lbl in zip(axes[:, 0], labels):
            y = df[lbl].to_numpy(dtype=float)
            e = df[f"{lbl} se"].to_numpy(dtype=float)
            for g, ms in groups.items():
                idx = [order.index(m) for m in ms]
                st = summary_df.loc[(g, lbl)]
                lo, hi = min(idx) - 0.45, max(idx) + 0.45
                ax.fill_between([lo, hi], st["mean"] - st["predicted"], st["mean"] + st["predicted"],
                                color="tab:green", alpha=0.15, lw=0, zorder=1)
                ax.plot([lo, hi], [st["mean"]] * 2, color="0.4", lw=1.0, zorder=2)
            ax.errorbar(x[~bad], y[~bad], yerr=e[~bad], fmt="o", ms=4, lw=1.1, color="0.25", zorder=3)
            if bad.any():
                ax.errorbar(x[bad], y[bad], yerr=e[bad], fmt="o", ms=4, lw=1.1, color="tab:red", zorder=4)
            ax.set_ylabel(lbl)
        axes[-1, 0].set_xticks(x)
        axes[-1, 0].set_xticklabels(order, rotation=45, ha="right", fontsize=7)
        note = " (red = detached walkers)" if bad.any() else ""
        axes[0, 0].set_title(f"{self.run_path.name} consistency{note}", fontsize=8.5)
        for tick, flag in zip(axes[-1, 0].get_xticklabels(), bad):
            if flag:
                tick.set_color("tab:red")
        fig.tight_layout()
        return fig


###############################
#  single posterior sample
###############################

class transit:
    def __init__(self, chain_path, transit_idx=None, burn_fraction=0.0):
        self.chain = chain_path if isinstance(chain_path, chain) else chain(chain_path, burn_fraction)
        self.chain_path = self.chain.chain_path
        samples, log_prob = self.chain.kept
        self.flat = samples.reshape(-1, samples.shape[-1])
        if transit_idx is None:
            transit_idx = int(np.argmax(log_prob.reshape(-1)))
        self.transit_idx = int(transit_idx % len(self.flat))

    @property
    def theta(self):
        return self.flat[self.transit_idx]

    @property
    def model(self):
        return TransitModel.from_theta(self.theta, self.chain.circular)

    def get_transit_params(self):
        row = {k: float(v[self.transit_idx]) for k, v in with_derived(self.flat, self.chain.circular).items()}
        row["log_prob"] = float(self.chain.kept[1].reshape(-1)[self.transit_idx])
        return pd.Series(row, name=f"{self.chain_path.stem} [{self.transit_idx}]")

    def plot_orbit(self, ax=None, cmap="viridis", color=None, hz=True, l_star=L_STAR, lw=1.6, title=None):
        m = self.model
        col = color or plt.get_cmap(cmap)(0.55)
        title = title if title is not None else f"P = {m.per:.0f} d, e = {m.ecc:.2f}, a = {m.a_au:.2f} AU"
        return _plot_orbits([m], [col], ax=ax, hz=hz, l_star=l_star, lw=lw, alpha=1.0, title=title)

    def light_curve(self, ax=None, data_path=None, cmap="viridis", color=None,
                    grid=400, lw=1.6, title=None, errors=True):
        t, flux = self.chain.photometry(data_path)
        fine = np.linspace(t.min(), t.max(), grid)
        m = self.model
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.4, 4.0))
        _plot_photometry(ax, t, flux, errors, float(np.exp(self.theta[IDX["ln_white_noise_amplitude"]])))
        lc = self.theta[IDX["out_of_transit_flux"]] * m.light_curve(
            fine, exp_time=K2_LONG_CADENCE, supersample_factor=self.chain.spec["supersample"])
        ax.plot(fine, lc, color=color or plt.get_cmap(cmap)(0.55), lw=lw, zorder=2,
                label=f"sample {self.transit_idx}")
        ax.set_xlabel("time [BKJD, d]")
        ax.set_ylabel("detrended flux")
        if title is not None:
            ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        return fig
