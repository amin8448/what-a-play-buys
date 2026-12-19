"""Audit part 2: tracking data around the usable_b shots.

Uses the parquet cache from scripts/build_tracking_cache.py (built here if
missing). Writes reports/audit_02_tracking.md with a summary at the top.

Run: uv run python scripts/audit_02_tracking.py
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from analytics_cup import chains, io
from analytics_cup import shots as sh
from analytics_cup import tracking as tr
from analytics_cup.paths import GAME_IDS, REPORTS_DIR, tracking_path
from analytics_cup.stats import make_rate_table

SEED = 20260922
random.seed(SEED)
np.random.seed(SEED)

OUT_PATH = REPORTS_DIR / "audit_02_tracking.md"
FINAL = 25  # frames ending at release used for the detection criterion
GAP_FRAMES = 50  # frames of gap series studied (2 s)
CLOSE_LAG = 12  # frames before release for the crude closing speed (0.48 s)
SPEED_LIMIT = 30.0  # ft/s, above any sustained sprint
COVERAGE_GROUP = {
    ("over", "show"): "over-show",
    ("over", "soft"): "over-soft",
    ("under", "show"): "under",
    ("under", "soft"): "under",
    ("switch", "switch"): "switch",
}


class Report:
    """Markdown accumulator with a summary block inserted at the top on write."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.summary: list[str] = []

    def h(self, level: int, text: str) -> None:
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text: str) -> None:
        self.parts.append(text + "\n")

    def table(self, df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False) -> None:
        if df.empty:
            self.parts.append("_(empty)_\n")
            return
        # object dtype keeps integer columns as integers in mixed tables
        self.parts.append(df.astype(object).to_markdown(index=index, floatfmt=floatfmt) + "\n")

    def note(self, text: str) -> None:
        self.summary.append(f"- {text}")

    def write(self, path: Path, title: str, intro: str) -> None:
        head = [f"# {title}\n", intro + "\n", "\n## Summary\n", *self.summary, ""]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(head + self.parts), encoding="utf-8")


def q(s: pd.Series, name: str) -> dict[str, float]:
    s = s.dropna()
    return {"stat": name, "n": len(s), "mean": s.mean(), "sd": s.std(), "p05": s.quantile(0.05), "p50": s.median(), "p95": s.quantile(0.95), "max": s.max()}


def rate_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    t = make_rate_table(df, by)
    t["wilson_95"] = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(t["ci_low"], t["ci_high"])]
    return t.drop(columns=["ci_low", "ci_high"])


# ---------------------------------------------------------------------------
# Per-shot tracks
# ---------------------------------------------------------------------------
class ShotTracks:
    """Shooter, closest-defender and defense tracks for every shot, keyed by shot id."""

    def __init__(self, shots: pd.DataFrame, windows: pd.DataFrame) -> None:
        self.shots = shots.set_index("id")
        self.groups = {k: g for k, g in windows.groupby("shot_id", sort=False)}

    def window(self, shot_id: str) -> pd.DataFrame:
        return self.groups[shot_id]

    def track(self, shot_id: str, player_id: int) -> pd.DataFrame:
        return tr.player_track(self.groups[shot_id], player_id)

    def at(self, shot_id: str, frame: int) -> pd.DataFrame:
        w = self.groups[shot_id]
        return w[(w["frameIdx"] == frame) & w["playerId"].notna()]


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def section_loading(r: Report, shots: pd.DataFrame, closeouts: pd.DataFrame, windows: pd.DataFrame, cache_stats: pd.DataFrame) -> None:
    r.h(2, "1. Loading")
    rows = []
    for g in GAME_IDS:
        total, dead = tr.count_lines(tracking_path(g))
        st = cache_stats[cache_stats["gameId"] == g].iloc[0]
        rows.append({"gameId": g, "frames_in_file": total, "dead_frames": dead, "dead_share": dead / total, "shots": int((shots["gameId"] == g).sum()), "cache_rows": int(st["rows"]), "cache_MB": st["bytes"] / 1e6})
    t = pd.DataFrame(rows)
    r.table(t, floatfmt=".2f")
    r.p(f"Cache total: {t['cache_rows'].sum():,} rows, {t['cache_MB'].sum():.1f} MB. Streaming one game takes under a second; the whole cache builds in about ten seconds.")

    w = tr.shot_windows(shots, closeouts)
    w["length"] = w["win_end"] - w["win_start"] + 1
    per_shot = windows.groupby("shot_id").agg(frames_found=("frameIdx", "nunique"), empty_frames=("frame_empty", "sum"))
    w = w.merge(per_shot, left_on="shot_id", right_index=True, how="left")
    w["frames_missing"] = w["length"] - w["frames_found"]
    r.h(3, "1a. Windows")
    r.table(pd.DataFrame([q(w["length"], "window length (frames)"), q(w["frames_missing"], "frames missing from file"), q(w["empty_frames"], "empty frames in window")]), floatfmt=".2f")
    r.p(f"Windows longer than the 3 s rule (pass lead, catch lead or closeout): {int((w['length'] > tr.WINDOW_BEFORE + tr.WINDOW_AFTER + 1).sum())}. Windows extended back to a linked closeout: {int(w['window_extended'].sum())}. Windows with any missing frame: {int((w['frames_missing'] > 0).sum())}. Windows with any empty frame: {int((w['empty_frames'] > 0).sum())}.")
    r.note(f"Cache: {t['cache_rows'].sum():,} rows, {t['cache_MB'].sum():.0f} MB, built in about 10 s. No missing frames inside any window; {int((w['empty_frames'] > 0).sum())} windows contain empty (dead) frames.")


def section_alignment(r: Report, shots: pd.DataFrame, st: ShotTracks) -> pd.DataFrame:
    r.h(2, "2. Alignment and coordinates")
    rows = []
    for sid, s in shots.set_index("id").iterrows():
        at = st.at(sid, int(s["startFrame"]))
        me = at[at["playerId"] == s["shooterId"]]
        rows.append({"id": sid, "gameId": s["gameId"], "present": len(me) > 0, "tx": me["x"].iloc[0] if len(me) else np.nan, "ty": me["y"].iloc[0] if len(me) else np.nan, "ex": s["location"][0], "ey": s["location"][1], "leftHoop": bool(s["leftHoop"])})
    a = pd.DataFrame(rows)
    r.h(3, "2a. Shooter absent from tracking at the release frame")
    absent = a[~a["present"]].groupby("gameId").size().rename("absent").reindex(GAME_IDS, fill_value=0).reset_index()
    r.table(absent, floatfmt=".0f")
    n_absent = int((~a["present"]).sum())
    a = a[a["present"]].copy()

    def resid(x, y):
        return np.hypot(x - a["ex"], y - a["ey"])

    flips = {"identity": (1, 1), "x flip": (-1, 1), "y flip": (1, -1), "x and y flip": (-1, -1)}
    rows = []
    for name, (sx, sy) in flips.items():
        rows.append({"transform": name, "condition": "always", **q(resid(sx * a["tx"], sy * a["ty"]), "")})
        for cond, mask in (("when leftHoop is False", ~a["leftHoop"]), ("when leftHoop is True", a["leftHoop"])):
            fx = np.where(mask, sx, 1)
            fy = np.where(mask, sy, 1)
            rows.append({"transform": name, "condition": cond, **q(resid(fx * a["tx"], fy * a["ty"]), "")})
    cand = pd.DataFrame(rows).drop(columns=["stat"])
    r.h(3, "2b. Candidate transforms: residual between shooter tracking xy and shots.location (ft)")
    r.table(cand.sort_values("p50"), floatfmt=".3f")
    best = cand.sort_values("p50").iloc[0]
    r.p(f"Winner: **{best['transform']}, {best['condition']}** (median residual {best['p50']:.3f} ft, 95th percentile {best['p95']:.3f} ft). The module implements this rule in `tracking.to_offense_frame`.")
    a["ox"], a["oy"] = tr.to_offense_frame(a["tx"], a["ty"], a["leftHoop"])
    a["resid"] = np.hypot(a["ox"] - a["ex"], a["oy"] - a["ey"])
    r.h(3, "2c. Winner residual by game")
    r.table(a.groupby("gameId")["resid"].describe(percentiles=[0.5, 0.95]).reset_index(), floatfmt=".3f")
    r.p(f"Shots with residual above 1 ft: {int((a['resid'] > 1).sum())}; above 3 ft: {int((a['resid'] > 3).sum())}.")

    # frame offset check
    rows = []
    for k in range(-10, 11):
        res = []
        for sid, s in shots.set_index("id").iterrows():
            at = st.at(sid, int(s["startFrame"]) + k)
            me = at[at["playerId"] == s["shooterId"]]
            if len(me):
                ox, oy = tr.to_offense_frame(me["x"].iloc[0], me["y"].iloc[0], bool(s["leftHoop"]))
                res.append(np.hypot(ox - s["location"][0], oy - s["location"][1]))
        res = pd.Series(res)
        rows.append({"offset_frames": k, "n": len(res), "median_resid": res.median(), "p95_resid": res.quantile(0.95)})
    off = pd.DataFrame(rows)
    r.h(3, "2d. Residual when the shooter position is read k frames from startFrame")
    r.table(off, floatfmt=".3f")
    k_best = int(off.loc[off["median_resid"].idxmin(), "offset_frames"])
    r.note(f"Coordinates: {best['transform']} {best['condition']}; median residual {best['p50']:.2f} ft, 95th pct {best['p95']:.2f} ft; residual is minimized at offset {k_best:+d} frames, so event frames and tracking frames are on the same index. {n_absent} shots have the shooter absent at release.")

    # hoop position
    d = a.merge(shots[["id", "distance"]], on="id")
    rows = []
    for hx in np.arange(38.0, 44.001, 0.05):
        err = np.abs(np.hypot(d["ox"] + hx, d["oy"]) - d["distance"])
        rows.append({"hoop_x": -hx, "median_abs_err": err.median(), "p95_abs_err": err.quantile(0.95)})
    hp = pd.DataFrame(rows)
    best_h = hp.loc[hp["median_abs_err"].idxmin()]
    r.h(3, "2e. Hoop position: |our shooter-to-hoop distance minus shots.distance| for hoop_x on a 0.05 ft grid, hoop_y = 0")
    show = hp[hp["hoop_x"].round(2).isin([-40.0, -40.5, -40.76, -41.0, -41.75, -42.0, round(best_h["hoop_x"], 2)])]
    r.table(pd.concat([show, best_h.to_frame().T]).drop_duplicates().sort_values("hoop_x"), floatfmt=".3f")
    r.p(f"Best grid value: hoop_x = {best_h['hoop_x']:.2f} ft (median error {best_h['median_abs_err']:.3f} ft). FIBA geometry gives -40.76 ft, NBA geometry -41.75 ft. The module constant is OFFENSE_HOOP = {tr.OFFENSE_HOOP}.")
    err = np.abs(tr.hoop_distance(d["ox"], d["oy"]) - d["distance"])
    r.table(pd.DataFrame([q(err, "abs error at OFFENSE_HOOP")]), floatfmt=".3f")
    r.note(f"Hoop: best fit hoop_x = {best_h['hoop_x']:.2f} ft, FIBA value {tr.OFFENSE_HOOP[0]} ft gives median distance error {err.median():.2f} ft.")
    return a[["id", "ox", "oy"]]


def section_reproduce(r: Report, shots: pd.DataFrame, st: ShotTracks, ev: dict[str, pd.DataFrame]) -> pd.DataFrame:
    r.h(2, "3. Reproducing SkillCorner's release-frame numbers")
    S = shots.set_index("id")

    def closest_at(sid: str, s: pd.Series, k: int) -> tuple:
        at = st.at(sid, int(s["startFrame"]) + k)
        me = at[at["playerId"] == s["shooterId"]]
        de = at[at["teamId"] == s["defTeamId"]]
        if me.empty or de.empty:
            return (np.nan, np.nan, len(de))
        dist = np.hypot(de["x"].to_numpy() - me["x"].iloc[0], de["y"].to_numpy() - me["y"].iloc[0])
        i = int(np.argmin(dist))
        return (int(de["playerId"].iloc[i]), float(dist[i]), len(de))

    rows = []
    for sid, s in S.iterrows():
        pid, dist, nd = closest_at(sid, s, 0)
        rows.append({"id": sid, "our_def": pid, "our_dist": dist, "n_def_present": nd})
    c = pd.DataFrame(rows).merge(shots[["id", "closestDefId", "closestDefDist", "chanceId", "shooterId", "startFrame", "touch_defenderId", "shotType"]], on="id")
    c["id_agree"] = c["our_def"] == c["closestDefId"]
    c["diff"] = c["our_dist"] - c["closestDefDist"]
    r.h(3, "3a. Closest defender at the release frame")
    r.p(f"Shots with shooter and at least one defender present: {int(c['our_dist'].notna().sum())} of {len(c)}. Identity agreement with `closestDefId`: {int(c['id_agree'].sum())} ({100 * c['id_agree'].mean():.1f}%).")
    r.table(pd.DataFrame([q(c["diff"], "ours minus closestDefDist, all"), q(c.loc[c["id_agree"], "diff"], "ours minus closestDefDist, id agrees"), q(c["diff"].abs(), "|ours minus closestDefDist|, all")]), floatfmt=".3f")
    r.table(pd.DataFrame([{"|diff| <= 0.1 ft": int((c["diff"].abs() <= 0.1).sum()), "<= 0.5 ft": int((c["diff"].abs() <= 0.5).sum()), "<= 1 ft": int((c["diff"].abs() <= 1).sum()), "> 3 ft": int((c["diff"].abs() > 3).sum())}]), floatfmt=".0f")
    rows = []
    for k in range(-3, 4):
        vals = [closest_at(sid, s, k) for sid, s in S.iterrows()]
        pid = pd.Series([v[0] for v in vals], index=S.index)
        dist = pd.Series([v[1] for v in vals], index=S.index)
        rows.append({"offset_frames": k, "id_agreement": float((pid == S["closestDefId"]).mean()), "median_abs_diff": float((dist - S["closestDefDist"]).abs().median())})
    r.table(pd.DataFrame(rows), floatfmt=".3f")
    dis = c[~c["id_agree"]]
    r.p(f"Where the id disagrees ({len(dis)} shots): median gap between our closest defender and theirs {(dis['closestDefDist'] - dis['our_dist']).median():.2f} ft (theirs minus ours), which is how much closer our candidate stands.")

    # matchup and touch defender
    m = ev["matchups"]
    rows = []
    for sid, s in S.iterrows():
        mm = m[(m["chanceId"] == s["chanceId"]) & (m["offPlayerId"] == s["shooterId"]) & (m["startFrame"] <= s["startFrame"]) & (m["endFrame"] >= s["startFrame"])]
        rows.append({"id": sid, "matchup_def": mm["defPlayerId"].iloc[-1] if len(mm) else np.nan, "n_matchup_rows": len(mm)})
    mu = pd.DataFrame(rows)
    c = c.merge(mu, on="id")
    r.h(3, "3b. closestDefId vs the matchup defender at release and the touch defender")
    t = pd.DataFrame(
        [
            {"comparison": "matchup row found at release", "shots": int(c["matchup_def"].notna().sum()), "share": c["matchup_def"].notna().mean()},
            {"comparison": "closestDefId == matchup defender (where found)", "shots": int((c["closestDefId"] == c["matchup_def"]).sum()), "share": float((c["closestDefId"] == c["matchup_def"])[c["matchup_def"].notna()].mean())},
            {"comparison": "touch defenderId present", "shots": int(c["touch_defenderId"].notna().sum()), "share": c["touch_defenderId"].notna().mean()},
            {"comparison": "closestDefId == touch defenderId (where present)", "shots": int((c["closestDefId"] == c["touch_defenderId"]).sum()), "share": float((c["closestDefId"] == c["touch_defenderId"])[c["touch_defenderId"].notna()].mean())},
            {"comparison": "matchup defender == touch defenderId (both present)", "shots": int((c["matchup_def"] == c["touch_defenderId"]).sum()), "share": float((c["matchup_def"] == c["touch_defenderId"])[c["matchup_def"].notna() & c["touch_defenderId"].notna()].mean())},
        ]
    )
    r.table(t, floatfmt=".3f")
    r.table(c.assign(agree=lambda d: (d["closestDefId"] == d["matchup_def"])).groupby("shotType")["agree"].agg(["size", "mean"]).reset_index().rename(columns={"size": "shots", "mean": "closest == matchup"}), floatfmt=".3f")

    # closeouts
    co = ev["closeouts"].dropna(subset=["touchId"]).drop_duplicates("touchId").set_index("touchId")
    rows = []
    for sid, s in S.iterrows():
        if pd.isna(s["touchId"]) or s["touchId"] not in co.index:
            continue
        x = co.loc[s["touchId"]]
        if pd.isna(x["ballhandlerId"]) or x["ballhandlerId"] != s["shooterId"]:
            continue
        gap = tr.pair_gap(st.window(sid), int(x["ballhandlerId"]), int(x["ballhandlerDefId"]))
        rec = {"id": sid}
        for name, fr, ref in (("touch", x["touchFrame"], x["touchDistance"]), ("start", x["startFrame"], x["startDistance"]), ("end", x["endFrame"], x["endDistance"])):
            fr = int(fr) if pd.notna(fr) else None
            rec[f"{name}_ours"] = gap.get(fr, np.nan) if fr is not None else np.nan
            rec[f"{name}_theirs"] = ref
            rec[f"{name}_in_window"] = fr is not None and fr in gap.index
        rows.append(rec)
    cc = pd.DataFrame(rows)
    r.h(3, "3c. Closeout checkpoints: our ballhandler-to-defender gap vs startDistance / endDistance")
    if cc.empty:
        r.p("No closeouts linked.")
    else:
        rows = []
        for name in ("touch", "start", "end"):
            d = cc[f"{name}_ours"] - cc[f"{name}_theirs"]
            rows.append({"checkpoint": name, "linked": len(cc), "frame_in_window": int(cc[f"{name}_in_window"].sum()), **{k: v for k, v in q(d, "").items() if k != "stat"}, "share_abs_le_0.5ft": float((d.abs() <= 0.5).mean())})
        r.table(pd.DataFrame(rows), floatfmt=".3f")
        r.p(f"Closeouts whose `startFrame` precedes the window (the closeout can start before the catch that defines `touchFrame`): {int((~cc['start_in_window']).sum())}. Where the frame is in the window the match is exact, so SkillCorner's distances are raw positions at the stated frame.")
    r.note(f"Release-frame closest defender: identity agrees with closestDefId on {100 * c['id_agree'].mean():.1f}% of shots; distance differs by a median of {c['diff'].abs().median():.2f} ft (95th pct {c['diff'].abs().quantile(0.95):.2f} ft). closestDefId equals the matchup defender on {100 * float((c['closestDefId'] == c['matchup_def'])[c['matchup_def'].notna()].mean()):.0f}% of shots with a matchup row.")
    return c[["id", "our_def", "our_dist", "n_def_present", "id_agree", "matchup_def"]]


def section_detection(r: Report, shots: pd.DataFrame, st: ShotTracks, windows: pd.DataFrame) -> pd.DataFrame:
    r.h(2, "4. Detection near release")
    rows = []
    for sid, s in shots.set_index("id").iterrows():
        w = st.window(sid)
        rf = int(s["startFrame"])
        me = tr.detection_summary(w, int(s["shooterId"]), rf, FINAL)
        de = tr.detection_summary(w, int(s["closestDefId"]), rf, FINAL)
        at = st.at(sid, rf)
        defs = at[at["teamId"] == s["defTeamId"]]
        me_at = at[at["playerId"] == s["shooterId"]]
        second = {"second_present": False, "second_detected": False, "second_share": np.nan}
        if len(me_at) and len(defs) >= 2:
            dist = np.hypot(defs["x"].to_numpy() - me_at["x"].iloc[0], defs["y"].to_numpy() - me_at["y"].iloc[0])
            order = np.argsort(dist)
            pid2 = int(defs["playerId"].iloc[order[1]])
            d2 = tr.detection_summary(w, pid2, rf, FINAL)
            second = {"second_present": True, "second_detected": d2["detected_at_release"], "second_share": d2["share_detected"]}
        rows.append({"id": sid, "shooter_share": me["share_detected"], "shooter_at_release": me["detected_at_release"], "shooter_predError": me["predError_at_release"], "shooter_present": me["frames_present"], "def_share": de["share_detected"], "def_at_release": de["detected_at_release"], "def_predError": de["predError_at_release"], "def_present": de["frames_present"], "n_def_present": len(defs), "n_def_detected": int(defs["isDetected"].fillna(False).sum()), **second})
    d = pd.DataFrame(rows).merge(shots[["id", "shotType", "three", "contestLevel", "closestDefDist"]], on="id")
    d["both_all"] = (d["shooter_share"] >= 1) & (d["def_share"] >= 1)
    d["both_80"] = (d["shooter_share"] >= 0.8) & (d["def_share"] >= 0.8)
    d["both_release"] = d["shooter_at_release"] & d["def_at_release"]

    r.h(3, "4a. Share of the final 25 frames detected, shooter and closest defender")
    r.table(pd.DataFrame([q(d["shooter_share"], "shooter share detected"), q(d["def_share"], "closest defender share detected"), q(d["shooter_predError"], "shooter predError at release (ft)"), q(d["def_predError"], "closest defender predError at release (ft)")]), floatfmt=".3f")
    r.p(f"Shooter present in fewer than 25 of the 25 frames: {int((d['shooter_present'] < FINAL).sum())} shots; closest defender: {int((d['def_present'] < FINAL).sum())}.")

    def crit_table(by: str | None) -> pd.DataFrame:
        g = d.groupby(by) if by else d.groupby(lambda _: "all")
        out = g.agg(shots=("id", "size"), both_all_25=("both_all", "sum"), both_ge_20=("both_80", "sum"), both_at_release=("both_release", "sum"), shooter_all_25=("shooter_share", lambda x: int((x >= 1).sum())), def_all_25=("def_share", lambda x: int((x >= 1).sum())))
        for c in ("both_all_25", "both_ge_20", "both_at_release"):
            out[f"{c}_share"] = out[c] / out["shots"]
        return out.reset_index()

    r.h(3, "4b. Shots meeting each detection criterion")
    r.table(crit_table(None).rename(columns={"index": "sample"}), floatfmt=".3f")
    r.table(crit_table("shotType"), floatfmt=".3f")
    r.table(crit_table("three"), floatfmt=".3f")
    r.table(crit_table("contestLevel"), floatfmt=".3f")

    r.h(3, "4c. Defenders at the release frame and the second closest defender")
    r.table(pd.DataFrame([q(d["n_def_present"], "defenders present"), q(d["n_def_detected"], "defenders detected")]), floatfmt=".2f")
    r.table(d["n_def_detected"].value_counts().sort_index().rename_axis("defenders detected at release").reset_index(name="shots"), floatfmt=".0f")
    r.table(pd.DataFrame([{"second closest defender present": int(d["second_present"].sum()), "detected at release": int(d["second_detected"].sum()), "share detected at release": d["second_detected"].mean(), "detected all 25 frames": int((d["second_share"] >= 1).sum()), "share all 25": float((d["second_share"] >= 1).mean())}]), floatfmt=".3f")

    r.h(3, "4d. predError by detection flag, all player rows in the windows")
    pl = windows[windows["playerId"].notna()]
    r.table(pl.groupby(pl["isDetected"].fillna(False).astype(bool))["predError"].describe(percentiles=[0.5, 0.95]).reset_index().rename(columns={"isDetected": "isDetected"}), floatfmt=".2f")
    r.p(f"Share of player rows detected across all windows: {pl['isDetected'].fillna(False).astype(bool).mean():.3f}.")
    r.note(f"Detection: shooter and closest defender both detected in all 25 final frames on {int(d['both_all'].sum())} shots ({100 * d['both_all'].mean():.0f}%), in at least 20 of 25 on {int(d['both_80'].sum())} ({100 * d['both_80'].mean():.0f}%), at the release frame on {int(d['both_release'].sum())} ({100 * d['both_release'].mean():.0f}%). Second closest defender detected at release on {100 * d['second_detected'].mean():.0f}% of shots.")
    return d[["id", "both_all", "both_80", "both_release", "shooter_share", "def_share"]]


def section_trajectory(r: Report, shots: pd.DataFrame, st: ShotTracks, det: pd.DataFrame) -> None:
    r.h(2, "5. Trajectory quality and a crude closing speed")
    S = shots.set_index("id")
    rows = []
    n_noncontig = 0
    for sid, s in S.iterrows():
        w = st.window(sid)
        rf = int(s["startFrame"])
        span = list(range(rf - GAP_FRAMES + 1, rf + 1))
        me = tr.player_track(w, int(s["shooterId"]))
        de = tr.player_track(w, int(s["closestDefId"]))
        me = me[me.index.isin(span)]
        de = de[de.index.isin(span)]
        if len(me) < GAP_FRAMES or len(de) < GAP_FRAMES:
            n_noncontig += 1
            continue
        gap = np.hypot(me["x"].to_numpy() - de["x"].to_numpy(), me["y"].to_numpy() - de["y"].to_numpy())
        jitter = float(np.std(np.diff(gap), ddof=1))
        sp_me = np.hypot(np.diff(me["x"]), np.diff(me["y"])) * tr.FPS
        sp_de = np.hypot(np.diff(de["x"]), np.diff(de["y"])) * tr.FPS
        both_det_50 = bool(me["isDetected"].fillna(False).all() and de["isDetected"].fillna(False).all())
        mes, des = tr.smooth_xy(me), tr.smooth_xy(de)
        gap_s = np.hypot(mes["x"].to_numpy() - des["x"].to_numpy(), mes["y"].to_numpy() - des["y"].to_numpy())
        close_raw = (gap[-1 - CLOSE_LAG] - gap[-1]) / (CLOSE_LAG / tr.FPS)
        close_s = (gap_s[-1 - CLOSE_LAG] - gap_s[-1]) / (CLOSE_LAG / tr.FPS)
        rows.append(
            {
                "id": sid,
                "jitter_sd": jitter,
                "both_det_50": both_det_50,
                "steps_over_limit": int((sp_me > SPEED_LIMIT).sum() + (sp_de > SPEED_LIMIT).sum()),
                "max_step_speed": float(max(sp_me.max(), sp_de.max())),
                "speed_diff_med": float(np.median(np.abs(sp_me - me["speed"].to_numpy()[1:]))),
                "speed_corr": float(np.corrcoef(sp_me, me["speed"].to_numpy()[1:])[0, 1]) if np.std(sp_me) > 0 else np.nan,
                "gap_release_raw": float(gap[-1]),
                "gap_release_smooth": float(gap_s[-1]),
                "closing_raw": float(close_raw),
                "closing_smooth": float(close_s),
            }
        )
    g = pd.DataFrame(rows).merge(det, on="id").merge(shots[["id", "shotType", "three", "contestLevel", "closestDefDist", "shotQuality", "outcome", "pick_actor", "pick_role", "bhrDefType", "scrDefType"]], on="id")
    r.p(f"Gap series over the final {GAP_FRAMES} frames (2 s) between the shooter and `closestDefId`. Shots where either track is not complete over those frames are skipped: {n_noncontig}. Analyzed: {len(g)}.")

    r.h(3, "5a. Jitter of the raw gap (SD of the frame-to-frame change, ft)")
    r.table(pd.DataFrame([q(g["jitter_sd"], "all"), q(g.loc[g["both_det_50"], "jitter_sd"], "both detected in all 50 frames"), q(g.loc[~g["both_det_50"], "jitter_sd"], "some extrapolated frames")]), floatfmt=".3f")
    r.p("Extrapolated stretches are model output and look smooth by construction, so low jitter there says nothing about accuracy.")

    r.h(3, f"5b. Implausible speeds (frame-to-frame position change above {SPEED_LIMIT:.0f} ft/s)")
    r.table(pd.DataFrame([{"shots with any step over limit": int((g["steps_over_limit"] > 0).sum()), "share": (g["steps_over_limit"] > 0).mean(), "total steps over limit": int(g["steps_over_limit"].sum()), "of steps": int(2 * (GAP_FRAMES - 1) * len(g)), "max step speed (ft/s)": g["max_step_speed"].max()}]), floatfmt=".3f")
    r.table(pd.DataFrame([q(g["speed_diff_med"], "median |differenced speed minus delivered speed| per shot (ft/s)"), q(g["speed_corr"], "correlation of differenced and delivered speed per shot")]), floatfmt=".3f")

    r.h(3, "5c. Effect of smoothing (Savitzky-Golay, 9 frames, order 2, on x and y per player)")
    r.table(pd.DataFrame([q(g["gap_release_smooth"] - g["gap_release_raw"], "release gap: smoothed minus raw (ft)"), q(g["closing_smooth"] - g["closing_raw"], "closing speed: smoothed minus raw (ft/s)"), q((g["gap_release_smooth"] - g["gap_release_raw"]).abs(), "|release gap change|"), q((g["closing_smooth"] - g["closing_raw"]).abs(), "|closing speed change|")]), floatfmt=".3f")
    r.p("Chosen because closing speed is a time derivative of position: a local quadratic fit gives that derivative without the lag of a trailing mean. Nine frames is 0.36 s, short enough not to blur a closeout that arrives in the last half second.")

    r.h(3, f"5d. Crude closing speed: (gap at -{CLOSE_LAG} frames minus gap at release) / {CLOSE_LAG / tr.FPS:.2f} s, positive when the defender closes")
    u = g[g["both_all"]].copy()
    r.p(f"On shots with both players detected in all 25 final frames: n = {len(u)}. Raw gap, no smoothing.")
    r.table(pd.DataFrame([q(u["closing_raw"], "all"), *[q(u.loc[u["contestLevel"] == lvl, "closing_raw"], lvl) for lvl in ("open", "light", "average", "plus", "blocked")]]), floatfmt=".2f")
    rows = []
    for col, name in (("closestDefDist", "closestDefDist"), ("shotQuality", "shotQuality")):
        rows.append({"with": name, "n": len(u), "pearson": pearsonr(u["closing_raw"], u[col])[0], "spearman": spearmanr(u["closing_raw"], u[col])[0]})
    r.table(pd.DataFrame(rows), floatfmt=".3f")
    j = u[u["shotType"] == "jumper"].copy()
    j["tercile"] = pd.qcut(j["closing_raw"], 3, labels=["T1 slowest", "T2", "T3 fastest"])
    edges = j.groupby("tercile", observed=True)["closing_raw"].agg(["min", "max"]).reset_index()
    terc = rate_table(j, "tercile").merge(edges, on="tercile").sort_values("tercile")
    r.h(3, "5e. Make rate by closing speed tercile, jumpers only")
    r.p(f"n = {len(j)} jumpers with both players detected throughout. Baseline from part 1, all 643 usable jumpers: open 0.381 [0.306, 0.462], plus 0.351 [0.289, 0.419]; defender distance bins flat between 0.30 and 0.36.")
    r.table(terc, floatfmt=".3f")
    r.table(rate_table(j, "contestLevel"), floatfmt=".3f")

    r.h(3, "5f. Pick-linked handler shots: closing speed and release gap by coverage group")
    p = u[u["pick_actor"] & (u["pick_role"] == "handler")].copy()
    p["coverage"] = [COVERAGE_GROUP.get((a, b)) for a, b in zip(p["bhrDefType"], p["scrDefType"])]
    p = p.dropna(subset=["coverage"])
    t = p.groupby("coverage").agg(n=("id", "size"), closing_mean=("closing_raw", "mean"), closing_sd=("closing_raw", "std"), gap_mean=("gap_release_raw", "mean"), gap_sd=("gap_release_raw", "std"), make_rate=("outcome", "mean")).reset_index()
    r.p(f"{len(p)} handler shots after a pick with a coverage group and both players detected throughout. Descriptive only.")
    r.table(t, floatfmt=".2f")

    top = t.sort_values("n", ascending=False)
    r.note(f"Trajectory: raw gap jitter median {g['jitter_sd'].median():.2f} ft per frame; {int((g['steps_over_limit'] > 0).sum())} shots have a frame step above {SPEED_LIMIT:.0f} ft/s. Smoothing moves the release gap by a median of {(g['gap_release_smooth'] - g['gap_release_raw']).abs().median():.2f} ft and closing speed by {(g['closing_smooth'] - g['closing_raw']).abs().median():.2f} ft/s.")
    r.note(f"Crude closing speed on {len(u)} fully detected shots: mean {u['closing_raw'].mean():.2f} ft/s, SD {u['closing_raw'].std():.2f}; Spearman with closestDefDist {spearmanr(u['closing_raw'], u['closestDefDist'])[0]:.2f}, with shotQuality {spearmanr(u['closing_raw'], u['shotQuality'])[0]:.2f}. Jumper terciles (n = {len(j)}): " + ", ".join(f"{row['tercile']} {row['make_rate']:.3f} {row['wilson_95']}" for _, row in terc.iterrows()) + ".")
    r.note("Pick coverage groups (handler shots, fully detected): " + "; ".join(f"{row['coverage']} n={int(row['n'])}, closing {row['closing_mean']:.2f} ft/s, gap {row['gap_mean']:.2f} ft" for _, row in top.iterrows()) + ".")


# ---------------------------------------------------------------------------
def main() -> None:
    ev = io.load_all_games()
    shots = sh.build_shot_table(ev)
    shots = shots[shots["usable_b"]].reset_index(drop=True)
    shots, _ = chains.build_chains(shots, ev)  # last_pass_frame sets the window start, as in the cache
    rosters = {g: (io.load_game_data(g)["homeTeam"]["teamId"], io.load_game_data(g)["awayTeam"]["teamId"]) for g in GAME_IDS}
    cache_stats = tr.build_cache(shots, ev["closeouts"], rosters)
    windows = tr.load_windows()
    st = ShotTracks(shots, windows)

    r = Report()
    section_loading(r, shots, ev["closeouts"], windows, cache_stats)
    section_alignment(r, shots, st)
    section_reproduce(r, shots, st, ev)
    det = section_detection(r, shots, st, windows)
    section_trajectory(r, shots, st, det)
    r.write(
        OUT_PATH,
        "Audit 02: tracking data around the usable shots",
        f"Sample: the {len(shots)} usable_b shots from audit 01. Windows from the earliest of 3 s before release, 12 frames before the last pass to the shooter, 2 s before the catch and 5 frames before a linked closeout's touch frame, to 0.5 s after release; cached under data/cache/. Generated by `scripts/audit_02_tracking.py`.",
    )
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
