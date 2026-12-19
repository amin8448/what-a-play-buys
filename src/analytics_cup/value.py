"""Created-shot value per chain and its decomposition into mix, openness and other.

V(c) = sum over outcomes o of s_co * P_co, with s_co the raw share of outcome o
among chain c's shots (the design 05 selection rule keeps raw shares) and P_co
the expected points of those shots.

Two versions of P for the shot families:
- own: the average predicted expected points of chain c's own shots of the
  family (their openness, shooters, distances and shot clocks);
- standardized: the average over every pair (i, j) of a pooled half-court shot
  i of the family and a chain-c shot j of the family, of the expected points
  with i's shooter, distance and clock and j's openness. It is the chain's
  openness applied to the league's mix of everything else.
For `foul drawn`, P is the expected free-throw points; its standardized
version is the pooled average, the same for every chain.

Small cells. A chain-by-family cell with fewer than `MIN_CELL_SHOTS` shots
takes the pooled family P (own and standardized), so it contributes through
the mix only.

Decomposition against a reference r (the pooled half court or a chain):
  mix      = sum_o (s_co - s_ro) * (Pstd_co + Pstd_ro) / 2
  openness = sum_o (Pstd_co - Pstd_ro) * (s_co + s_ro) / 2
  other    = [V_own(c) - V_std(c)] - [V_own(r) - V_std(r)]
so that mix + openness = V_std(c) - V_std(r) (Kitagawa) and
mix + openness + other = V_own(c) - V_own(r) exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from analytics_cup import points as pt

MIN_CELL_SHOTS = 10
CHAIN_ORDER = ["pick", "drive", "drive_kick", "drive_pop", "pick_kick", "handoff", "offball", "iso_post", "pass_other", "none_orb", "none_set"]


def shares(d: pd.DataFrame) -> pd.Series:
    """Share of each outcome in `d` (index OUTCOMES)."""
    return d["outcome5"].value_counts(normalize=True).reindex(pt.OUTCOMES, fill_value=0.0)


def _ep_attempts(p: np.ndarray, value: np.ndarray, andone: np.ndarray, ft_rate: float) -> np.ndarray:
    return pt.expected_points_made(value, p, andone, ft_rate)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


@dataclass
class Reference:
    """The pooled half court a chain is compared with: what `chain_tables` needs besides the chain's own shots.

    `rest` holds, per shot family, the non-openness part of the make model's
    linear predictor for every pooled attempt (the standardized P averages a
    chain's openness over these). `own`, `std`, `count` and `shares` are per
    outcome; `shots` is the size of the pooled sample.
    """

    rest: dict[str, np.ndarray]
    own: dict[str, float]
    std: dict[str, float]
    count: dict[str, int]
    shares: dict[str, float]
    shots: int


def scored(model: pt.MakeModel, d: pd.DataFrame, ft_rate: float, andone: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the value sample into attempts and fouled misses and add `_a`, `_b` (attempts) and `_ep`."""
    att = d[d["outcome5"] != "foul drawn"]
    fouls = d[d["outcome5"] == "foul drawn"]
    a, b = model.linear_parts(att)
    att = att.assign(_a=a, _b=b)
    att["_ep"] = _ep_attempts(_sigmoid(a + b), att["value"].to_numpy(), att["family"].map(andone).to_numpy(), ft_rate)
    foul_ep = pt.expected_points_foul(fouls["three"].to_numpy(), ft_rate)
    fouls = fouls.assign(_ep=foul_ep)
    return att, fouls


def reference_from(att: pd.DataFrame, fouls: pd.DataFrame, ft_rate: float, andone: dict[str, float]) -> Reference:
    """The pooled reference of scored attempts and fouled misses (see `scored`)."""
    rest, own, std, count = {}, {}, {}, {}
    for f in pt.SHOT_FAMILIES:
        pooled_f = att[att["family"] == f]
        val = 3.0 if f == "three" else 2.0
        k = val + andone[f] * ft_rate
        ai = pooled_f["_a"].to_numpy()
        rest[f] = ai
        own[f] = float(pooled_f["_ep"].mean())
        std[f] = float(k * _sigmoid(ai[:, None] + pooled_f["_b"].to_numpy()[None, :]).mean())
        count[f] = len(pooled_f)
    pooled_foul = float(fouls["_ep"].mean()) if len(fouls) else 0.0
    own["foul drawn"] = std["foul drawn"] = pooled_foul
    count["foul drawn"] = len(fouls)
    s = shares(pd.concat([att, fouls]))
    return Reference(rest, own, std, count, {o: float(s[o]) for o in pt.OUTCOMES}, len(att) + len(fouls))


def chain_tables(att: pd.DataFrame, fouls: pd.DataFrame, chains: list[str], ref: Reference, ft_rate: float, andone: dict[str, float]) -> dict[str, pd.DataFrame]:
    """Own and standardized P per chain and outcome against `ref`, plus the reference row `pooled`, and the cell counts."""
    own = pd.DataFrame(index=[*chains, "pooled"], columns=pt.OUTCOMES, dtype=float)
    std = own.copy()
    count = pd.DataFrame(0, index=own.index, columns=pt.OUTCOMES)
    for o in pt.OUTCOMES:
        own.loc["pooled", o] = ref.own[o]
        std.loc["pooled", o] = ref.std[o]
        count.loc["pooled", o] = ref.count[o]
    for f in pt.SHOT_FAMILIES:
        pooled_f = att[att["family"] == f]
        val = 3.0 if f == "three" else 2.0
        k = val + andone[f] * ft_rate
        ai = ref.rest[f]
        for ch in chains:
            cf = pooled_f[pooled_f["chain_coarse"] == ch]
            count.loc[ch, f] = len(cf)
            if len(cf) < MIN_CELL_SHOTS:
                own.loc[ch, f] = own.loc["pooled", f]
                std.loc[ch, f] = std.loc["pooled", f]
                continue
            own.loc[ch, f] = cf["_ep"].mean()
            std.loc[ch, f] = k * _sigmoid(ai[:, None] + cf["_b"].to_numpy()[None, :]).mean()
    for ch in chains:
        cf = fouls[fouls["chain_coarse"] == ch]
        count.loc[ch, "foul drawn"] = len(cf)
        own.loc[ch, "foul drawn"] = cf["_ep"].mean() if len(cf) >= MIN_CELL_SHOTS else ref.own["foul drawn"]
        std.loc[ch, "foul drawn"] = ref.std["foul drawn"]
    return {"own": own, "std": std, "count": count}


def point_tables(model: pt.MakeModel, d: pd.DataFrame, chains: list[str], ft_rate: float, andone: dict[str, float]) -> dict[str, pd.DataFrame]:
    """Own and standardized P per chain and outcome, plus the pooled reference.

    `d` holds the value sample (attempts and fouled misses) with the make-model
    features on attempts; the reference is `d` pooled. Returns frames indexed
    by chain (plus `pooled`) with one column per outcome, and the cell counts.
    """
    att, fouls = scored(model, d, ft_rate, andone)
    return chain_tables(att, fouls, chains, reference_from(att, fouls, ft_rate, andone), ft_rate, andone)


def value_table(d: pd.DataFrame, tables: dict[str, pd.DataFrame], chains: list[str], ref: Reference | None = None) -> pd.DataFrame:
    """V_own and V_std per chain and for the reference (`d` pooled unless `ref` is given), with the shares used."""
    rows = []
    for ch in [*chains, "pooled"]:
        if ch == "pooled" and ref is not None:
            s, n = pd.Series(ref.shares).reindex(pt.OUTCOMES), ref.shots
        else:
            s = shares(d if ch == "pooled" else d[d["chain_coarse"] == ch])
            n = int(len(d) if ch == "pooled" else (d["chain_coarse"] == ch).sum())
        rows.append(
            {
                "chain": ch,
                "shots": n,
                "V_own": float((s * tables["own"].loc[ch]).sum()),
                "V_std": float((s * tables["std"].loc[ch]).sum()),
                **{f"share:{o}": s[o] for o in pt.OUTCOMES},
            }
        )
    return pd.DataFrame(rows).set_index("chain")


def decompose(d: pd.DataFrame, tables: dict[str, pd.DataFrame], vt: pd.DataFrame, chain: str, ref: str, ref_shares: dict[str, float] | None = None) -> dict[str, float]:
    """Mix, openness and other parts of V_own(chain) - V_own(ref); see the module docstring.

    `ref_shares` replaces the pooled shares of `d` when `ref` is `pooled` (a stored reference).
    """
    sc = shares(d[d["chain_coarse"] == chain])
    if ref == "pooled" and ref_shares is not None:
        sr = pd.Series(ref_shares).reindex(pt.OUTCOMES)
    else:
        sr = shares(d if ref == "pooled" else d[d["chain_coarse"] == ref])
    pc, pr = tables["std"].loc[chain], tables["std"].loc[ref]
    mix = float(((sc - sr) * (pc + pr) / 2).sum())
    openness = float(((pc - pr) * (sc + sr) / 2).sum())
    other = float((vt.loc[chain, "V_own"] - vt.loc[chain, "V_std"]) - (vt.loc[ref, "V_own"] - vt.loc[ref, "V_std"]))
    total = float(vt.loc[chain, "V_own"] - vt.loc[ref, "V_own"])
    return {"mix": mix, "openness": openness, "other": other, "total": total}


def run(d: pd.DataFrame, spec: str, chains: list[str], ft_rate: float, andone: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit the make model on the attempts in `d`, then V and both decompositions."""
    model = pt.fit_make(d[d["outcome5"] != "foul drawn"], spec)
    tables = point_tables(model, d, chains, ft_rate, andone)
    vt = value_table(d, tables, chains)
    rows = []
    for ref in ("pooled", "pick_kick"):
        for ch in chains:
            if ch == ref:
                continue
            rows.append({"reference": ref, "chain": ch, **decompose(d, tables, vt, ch, ref)})
    return vt, pd.DataFrame(rows), tables


def bootstrap(d: pd.DataFrame, spec: str, chains: list[str], ft_rate: float, andone: dict[str, float], n_boot: int = 500, seed: int = 20261001):
    """Resample shots within chain, refit the make model, recompute V and the decompositions."""
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in d.groupby("chain_coarse")]
    v_draws, dec_draws, failed = [], [], 0
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in groups])
        s = d.loc[idx].reset_index(drop=True)
        try:
            vt, dec, _ = run(s, spec, chains, ft_rate, andone)
        except (np.linalg.LinAlgError, ValueError):
            failed += 1
            continue
        v_draws.append(vt[["V_own", "V_std"]].assign(draw=b).reset_index())
        dec_draws.append(dec.assign(draw=b))
    return pd.concat(v_draws, ignore_index=True), pd.concat(dec_draws, ignore_index=True), failed


def cluster_bootstrap(
    d: pd.DataFrame, spec: str, chains: list[str], ft_rate: float, andone: dict[str, float], n_boot: int = 500, seed: int = 20261001
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Resample whole games with replacement, refit the make model, recompute the decomposition against the pooled half court.

    A chain with fewer than `MIN_CELL_SHOTS` shots in a draw is left out of that
    draw (its parts are not computed there). Returns the decomposition draws, one
    row per draw with a flag per chain for "fewer than `MIN_CELL_SHOTS` shots or
    missing", and the number of draws whose fit failed.
    """
    rng = np.random.default_rng(seed)
    games = np.sort(d["gameId"].unique())
    rows_of = {g: d.index[d["gameId"] == g].to_numpy() for g in games}
    dec_draws, thin, failed = [], [], 0
    for b in range(n_boot):
        pick = rng.choice(games, size=len(games), replace=True)
        s = d.loc[np.concatenate([rows_of[g] for g in pick])].reset_index(drop=True)
        n = s["chain_coarse"].value_counts()
        present = [c for c in chains if n.get(c, 0) >= MIN_CELL_SHOTS]
        thin.append({"draw": b, **{c: c not in present for c in chains}})
        try:
            model = pt.fit_make(s[s["outcome5"] != "foul drawn"], spec)
            tables = point_tables(model, s, present, ft_rate, andone)
            vt = value_table(s, tables, present)
            dec_draws.append(pd.DataFrame([{"draw": b, "chain": c, **decompose(s, tables, vt, c, "pooled")} for c in present]))
        except (np.linalg.LinAlgError, ValueError):
            failed += 1
    return pd.concat(dec_draws, ignore_index=True), pd.DataFrame(thin), failed


# ---------------------------------------------------------------------------
# Robustness of the value split (design 06, section I)
# ---------------------------------------------------------------------------
def bootstrap_indices(d: pd.DataFrame, n_boot: int = 500, seed: int = 20261001) -> list[np.ndarray]:
    """Row labels of each resample of shots within chain, drawn exactly as `bootstrap` draws them (same seed, same order)."""
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in d.groupby("chain_coarse")]
    return [np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in groups]) for _ in range(n_boot)]


def price_with_probability(d: pd.DataFrame, prob, andone: dict[str, float], ft_rate: float) -> pd.Series:
    """Expected points per row: attempts priced with the make probability `prob` (aligned with `d`), fouled misses as in `scored`."""
    p = np.asarray(prob, dtype=float)
    att = (d["outcome5"] != "foul drawn").to_numpy()
    ep = pd.Series(np.nan, index=d.index)
    ep[att] = pt.expected_points_made(d.loc[att, "value"].to_numpy(), p[att], d.loc[att, "family"].map(andone).to_numpy(), ft_rate)
    ep[~att] = pt.expected_points_foul(d.loc[~att, "three"].to_numpy(), ft_rate)
    return ep


def recalibrate_within_family(d: pd.DataFrame, prob, lo: float = 0.005, hi: float = 0.995) -> pd.Series:
    """A probability shifted on the logit scale within each shot family so that its mean over the family's attempts equals their make rate.

    The ranking of attempts within a family is kept; `prob` is clipped to
    [lo, hi] first. Fouled misses get NaN.
    """
    att = (d["outcome5"] != "foul drawn").to_numpy()
    z = pt.logit(np.clip(np.asarray(prob, dtype=float), lo, hi))
    out = pd.Series(np.nan, index=d.index)
    for f in pt.SHOT_FAMILIES:
        m = att & (d["family"] == f).to_numpy()
        if not m.any():
            continue
        zf, target = z[m], float(d.loc[m, "outcome"].mean())
        shift = brentq(lambda c, zf=zf, target=target: float((1 / (1 + np.exp(-(zf + c)))).mean()) - target, -5, 5)
        out[m] = 1 / (1 + np.exp(-(zf + shift)))
    return out


def own_tables(d: pd.DataFrame, ep: pd.Series, chains: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expected points P and shares S per chain and outcome from per-row expected points `ep`, plus the pooled row.

    P is the mean over the chain's own shots of that outcome; a chain-by-outcome
    cell with fewer than `MIN_CELL_SHOTS` shots takes the pooled value.
    """
    dd = d.assign(_ep=ep)
    pooled = dd.groupby("outcome5")["_ep"].mean().reindex(pt.OUTCOMES)
    P = pd.DataFrame(index=[*chains, "pooled"], columns=pt.OUTCOMES, dtype=float)
    S = P.copy()
    P.loc["pooled"] = pooled
    S.loc["pooled"] = shares(dd)
    for ch in chains:
        cd = dd[dd["chain_coarse"] == ch]
        n = cd["outcome5"].value_counts().reindex(pt.OUTCOMES, fill_value=0)
        m = cd.groupby("outcome5")["_ep"].mean().reindex(pt.OUTCOMES)
        P.loc[ch] = np.where(n >= MIN_CELL_SHOTS, m, pooled)
        S.loc[ch] = shares(cd)
    return P, S


def two_part_split(P: pd.DataFrame, S: pd.DataFrame, chains: list[str]) -> pd.DataFrame:
    """V per chain and its difference from the pooled row split into mix and within family (Kitagawa midpoint weights).

    mix = sum_o (s_co - s_ro)(P_co + P_ro)/2, within = sum_o (P_co - P_ro)(s_co + s_ro)/2;
    mix + within = V(c) - V(pooled) exactly.
    """
    vr = float((S.loc["pooled"] * P.loc["pooled"]).sum())
    rows = []
    for ch in chains:
        sc, sr, pc, pr = S.loc[ch], S.loc["pooled"], P.loc[ch], P.loc["pooled"]
        v = float((sc * pc).sum())
        rows.append({"chain": ch, "V": v, "total": v - vr, "mix": float(((sc - sr) * (pc + pr) / 2).sum()), "within": float(((pc - pr) * (sc + sr) / 2).sum())})
    rows.append({"chain": "pooled", "V": vr, "total": 0.0, "mix": 0.0, "within": 0.0})
    return pd.DataFrame(rows)


def bootstrap_p(draws) -> float:
    """Two-sided bootstrap p-value for a zero difference: twice the smaller tail share at zero, with the +1 correction."""
    draws = np.asarray(draws, dtype=float)
    tail = min((draws <= 0).sum(), (draws >= 0).sum())
    return float(min(1.0, 2 * (tail + 1) / (len(draws) + 1)))


def benjamini_hochberg(p, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg step-up: rejections at false-discovery rate `q` and adjusted p-values."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    out = np.empty(m)
    out[order] = adj
    return out <= q, out


def tost(draws, margin: float) -> tuple[float, bool]:
    """Two one-sided tests of a difference against +-margin from bootstrap draws.

    Returns the TOST p-value (the larger one-sided tail share beyond the margins,
    with the +1 correction) and whether the 90% percentile interval lies inside
    (-margin, +margin), the 5% level equivalence decision.
    """
    draws = np.asarray(draws, dtype=float)
    b = len(draws)
    p = max(((draws <= -margin).sum() + 1) / (b + 1), ((draws >= margin).sum() + 1) / (b + 1))
    lo, hi = np.quantile(draws, [0.05, 0.95])
    return float(p), bool(-margin < lo and hi < margin)

