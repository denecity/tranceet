import batman
import emcee
import numpy as np

from .stats import IDX, NAMES, active_mask, log_likelihood, log_prior, sample_prior
from .transit import K2_LONG_CADENCE, TransitModel, inc_from_b

ALGOS = ("own", "paper")
DATA_HEADER_LINES = 15


def load_photometry(data_path, window): # (time, detrended flux) in window around transit
    data = np.loadtxt(data_path, skiprows=DATA_HEADER_LINES)
    mask = np.abs(data[:, 0] - window["center"]) < window["half_width"]
    return data[mask, 0], data[mask, 2]


class Posterior:
    def __init__(self, spec, data_path):
        window = spec["window"]
        self.t, self.flux = load_photometry(data_path, window)
        self.priors = spec["priors"]
        self.circular = self.priors["eccentricity"]["dist"] == "circular"
        self.frozen = spec.get("frozen") or {}
        self.active = active_mask(self.frozen)
        self._template = np.zeros(len(NAMES))
        for name, value in self.frozen.items():
            self._template[IDX[name]] = value

        # init batman once so the supersampled time grid is reused
        ref = TransitModel(window["center"], 350.0, 0.0136, inc_from_b(0.28, 267),
                           267.0, 0.0, 90.0, 0.60, 0.12)
        self._batman = batman.TransitModel(ref.to_batman(), self.t,
                                           supersample_factor=spec["supersample"],
                                           exp_time=K2_LONG_CADENCE)

    def model_flux(self, theta):
        model = TransitModel.from_theta(theta, self.circular)
        return theta[IDX["out_of_transit_flux"]] * self._batman.light_curve(model.to_batman())

    def __call__(self, theta):
        if self.frozen:
            full = self._template.copy()
            full[self.active] = theta
            theta = full
        lp = log_prior(theta, self.priors)
        if not np.isfinite(lp):
            return -np.inf
        sigma = np.exp(theta[IDX["ln_white_noise_amplitude"]])
        ll = log_likelihood(self.flux, self.model_flux(theta), sigma)
        return lp + ll if np.isfinite(ll) else -np.inf


def _sample(sampler, state, n, report, phase):
    every = max(n // 100, 1)
    for i, _ in enumerate(sampler.sample(state, iterations=n), 1):
        if i % every == 0 or i == n:
            report(f"{phase} {i}/{n}")


def run_chain(spec, data_path, report=print, algo=None):
    algo = algo or spec.get("algo", "own")
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {ALGOS}, got {algo!r}")

    rng = np.random.default_rng(spec["seed"])
    frozen = spec.get("frozen") or {}
    active = active_mask(frozen)
    moves = [(getattr(emcee.moves, name)(), weight) for name, weight in spec["moves"].items()]
    sampler = emcee.EnsembleSampler(spec["nwalkers"], int(active.sum()),
                                    Posterior(spec, data_path), moves=moves)
    sampler.random_state = np.random.RandomState(spec["seed"]).get_state()
    p0 = sample_prior(spec["priors"], spec["nwalkers"], rng, frozen)[:, active]
    _sample(sampler, p0, spec["nburn"], report, "burn-in")

    if algo == "paper":
        start = sampler.get_last_sample()
        report(f"drop {spec['nburn']} burn-in steps, best log prob "
               f"{sampler.get_log_prob()[-1].max():.1f}")
    else: # restart walkers around best ones
        last, lp = sampler.get_chain()[-1], sampler.get_log_prob()[-1]
        report(f"restart from top {spec['restart_keep']}, best log prob {lp.max():.1f}")
        top = last[np.argsort(lp)[-spec["restart_keep"]:]]
        start = top[rng.integers(len(top), size=spec["nwalkers"])]
        start = start + spec["restart_jitter"] * top.std(axis=0) * rng.normal(size=start.shape)

    sampler.reset()
    _sample(sampler, start, spec["nsteps"], report, "sampling")
    return sampler
