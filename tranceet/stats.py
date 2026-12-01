import numpy as np

# parameter order in saved chains (do not reorder)
NAMES = (
    "mid_transit_time",                            # BKJD
    "ln_orbital_period",                           # ln(d)
    "impact_parameter",                            # R_star
    "ln_planet_to_star_radius_ratio",
    "limb_darkening_linear_coefficient",
    "limb_darkening_quadratic_coefficient",
    "log10_stellar_density",                       # log10(g cm^-3)
    "log10_stellar_mass",                          # log10(M_sun)
    "out_of_transit_flux",
    "ln_white_noise_amplitude",
    "sqrt_eccentricity_cos_periastron_argument",   # h = sqrt(e) cos w
    "sqrt_eccentricity_sin_periastron_argument",   # q = sqrt(e) sin w
)
IDX = {name: i for i, name in enumerate(NAMES)}
LD = [IDX["limb_darkening_linear_coefficient"], IDX["limb_darkening_quadratic_coefficient"]]
ECC = [IDX["sqrt_eccentricity_cos_periastron_argument"],
       IDX["sqrt_eccentricity_sin_periastron_argument"]]


###############################
#  frozen parameters
###############################

def active_mask(frozen=None):
    mask = np.ones(len(NAMES), dtype=bool)
    for name in frozen or {}:
        if name not in IDX:
            raise ValueError(f"unknown frozen parameter: {name!r}")
        mask[IDX[name]] = False
    if not mask.any():
        raise ValueError("all parameters are frozen")
    return mask


def expand(reduced, frozen=None): # (..., n_active) -> (..., 12)
    reduced = np.asarray(reduced, dtype=float)
    if not frozen:
        return reduced
    mask = active_mask(frozen)
    full = np.empty(reduced.shape[:-1] + (len(NAMES),), dtype=float)
    full[..., mask] = reduced
    for name, value in frozen.items():
        full[..., IDX[name]] = value
    return full


def log_likelihood(flux, model_flux, sigma):
    r = (flux - model_flux) / sigma
    return -0.5 * np.sum(r ** 2) - flux.size * np.log(sigma * np.sqrt(2 * np.pi))


def physical_ld(u1, u2):
    return u1 > 0 and u1 + u2 < 1 and u1 + 2 * u2 > 0


def transit_factor(e, sin_w): # geometric transit probability weighting
    return (1 + e * sin_w) / (1 - e ** 2)


def e_logpdf(e, p):
    if p["dist"] == "rayleigh":
        return np.log(e) - 2 * np.log(p["scale"]) - 0.5 * (e / p["scale"]) ** 2
    if p["dist"] == "beta":
        return (p["a"] - 1) * np.log(e) + (p["b"] - 1) * np.log1p(-e)
    return 0.0 # uniform / circular


def e_draw(p, rng):
    if p["dist"] == "rayleigh":
        return rng.rayleigh(p["scale"])
    if p["dist"] == "beta":
        return rng.beta(p["a"], p["b"])
    if p["dist"] in ("uniform", "circular"):
        return rng.uniform(0, p["e_max"])
    raise ValueError(f"unknown eccentricity dist: {p['dist']!r}")


def log_prior(theta, priors):
    lp = 0.0

    for key, p in priors.items():
        dist = p["dist"]

        if key == "limb_darkening":
            if dist == "physical" and not physical_ld(*theta[LD]):
                return -np.inf
            lp -= 0.5 * np.sum(((theta[LD] - p["mu"]) / p["sigma"]) ** 2)

        elif key == "eccentricity":
            h, q = theta[ECC]
            e = h * h + q * q
            if not e < p["e_max"]:
                return -np.inf
            if dist != "circular":
                lp += e_logpdf(e, p)
                if p["transit_weighted"]:
                    lp += np.log(transit_factor(e, q / np.sqrt(e) if e > 0 else 0.0))
        else:
            x = theta[IDX[key]]
            if dist in ("uniform", "single_transit"):
                if not p["low"] <= x < p["high"]:
                    return -np.inf
                lp += -np.log(p["high"] - p["low"]) if dist == "uniform" else p["exponent"] * x

            elif dist == "normal":
                lp -= 0.5 * ((x - p["mu"]) / p["sigma"]) ** 2

            elif dist == "impact": # b ~ U(0, 1 + k)
                k = np.exp(theta[IDX["ln_planet_to_star_radius_ratio"]])
                if not 0 <= x <= 1 + k:
                    return -np.inf
                lp -= np.log1p(k)

    return lp


def _sample_one(priors, rng, frozen=None): # impact last because it depends on k
    theta = np.full(len(NAMES), np.nan)

    for key, p in sorted(priors.items(), key=lambda item: item[1]["dist"] == "impact"):
        dist = p["dist"]
        if key == "limb_darkening":
            u = rng.normal(p["mu"], p["sigma"])
            while dist == "physical" and not physical_ld(*u):
                u = rng.normal(p["mu"], p["sigma"])
            theta[LD] = u

        elif key == "eccentricity":
            weighted = dist != "circular" and p["transit_weighted"]
            while True:
                e, w = e_draw(p, rng), rng.uniform(0, 2 * np.pi)
                if e < p["e_max"] and (not weighted or rng.uniform(0, transit_factor(p["e_max"], 1))
                                       < transit_factor(e, np.sin(w))):
                    break
            theta[ECC] = np.sqrt(e) * np.cos(w), np.sqrt(e) * np.sin(w)

        elif dist == "uniform":
            theta[IDX[key]] = rng.uniform(p["low"], p["high"])

        elif dist == "normal":
            theta[IDX[key]] = rng.normal(p["mu"], p["sigma"])

        elif dist == "single_transit":
            x = p["exponent"]
            lo, hi = np.exp(p["low"] * x), np.exp(p["high"] * x)
            theta[IDX[key]] = np.log(lo + rng.uniform() * (hi - lo)) / x

        elif dist == "impact":
            k = np.exp(theta[IDX["ln_planet_to_star_radius_ratio"]])
            theta[IDX[key]] = rng.uniform(0, 1 + k)

    for name, value in (frozen or {}).items():
        theta[IDX[name]] = value

    if np.isnan(theta).any():
        raise ValueError(f"missing prior for {[NAMES[i] for i in np.flatnonzero(np.isnan(theta))]}")
    return theta


def sample_prior(priors, n, rng=None, frozen=None):
    rng = np.random.default_rng(rng)
    return np.array([_sample_one(priors, rng, frozen) for _ in range(n)])
