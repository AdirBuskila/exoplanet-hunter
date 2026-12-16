# AI-assisted (Claude): do the background jumps come from asteroids? Daily task, 16 Dec 2026.
"""Usage:
    python scripts/37_background_ecliptic.py --date <YYYY-MM-DD> --search <name> <candidates.csv> <star list> [--search ...]
        -> results/background_ecliptic_<date>.md (counts only, no star names)

Asteroids move close to the ecliptic, the plane of the planets' orbits. If the dips that background.py calls a background jump
are passing asteroids, their stars must lie close to the ecliptic; the test itself knows nothing about positions. Compared
with: the dips that pass the background test, and 400 random light curves of the same search. Positions: TIC, from MAST.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import RESULTS_DIR

NEAR_DEG = 15.0


def ecliptic_lat(ra, dec) -> np.ndarray:
    """|ecliptic latitude| in degrees."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(np.asarray(ra, float) * u.deg, np.asarray(dec, float) * u.deg)
    return np.abs(c.barycentrictrueecliptic.lat.deg)


def tic_latitudes(tics) -> dict:
    from astroquery.mast import Catalogs
    ids, out = sorted({int(t) for t in tics}), {}
    for i in range(0, len(ids), 200):
        t = Catalogs.query_criteria(catalog="Tic", ID=ids[i:i + 200])
        out.update(zip((int(x) for x in t["ID"]), ecliptic_lat(t["ra"], t["dec"])))
    return out


def row(search, group, lat) -> dict:
    lat = np.asarray(lat, float)
    return {"search": search, "group": group, "stars": len(lat), "median distance from the ecliptic (deg)": f"{np.median(lat):.0f}",
            f"closer than {NEAR_DEG:g} deg": f"{int((lat < NEAR_DEG).sum())} ({100 * (lat < NEAR_DEG).mean():.0f}%)"}


def main(argv=None):
    from scipy.stats import fisher_exact
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--search", nargs=3, action="append", required=True, metavar=("NAME", "CANDIDATES", "TARGETS"))
    args = ap.parse_args(argv)
    ev, ref = [], {}
    for name, table, targets in args.search:
        d = pd.read_csv(table)
        ev.append(d[d["bkg_status"].isin(["ok", "background"])].assign(search=name).drop_duplicates(["tic", "bkg_status"]))
        ref[name] = pd.read_csv(targets)["tic"].sample(400, random_state=1)
    ev = pd.concat(ev)
    pos = tic_latitudes(list(ev["tic"]) + [t for r in ref.values() for t in r])
    ev["lat"] = ev["tic"].map(pos)
    rows = []
    for name in ref:
        g = ev[ev["search"] == name]
        rows += [row(name, "background jump", g.loc[g["bkg_status"] == "background", "lat"]),
                 row(name, "passes the background test", g.loc[g["bkg_status"] == "ok", "lat"]),
                 row(name, "random light curves", [pos[t] for t in ref[name] if t in pos])]
    bad, ok = (ev.loc[ev["bkg_status"] == s, "lat"] for s in ("background", "ok"))
    p = fisher_exact([[(x < NEAR_DEG).sum(), (x >= NEAR_DEG).sum()] for x in (bad, ok)]).pvalue
    t = pd.DataFrame(rows)
    lines = [f"# Are the background jumps asteroids? - {args.date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/37_background_ecliptic.py`. Counts only.", "",
             "Asteroids stay close to the ecliptic, the plane of the planets' orbits. The background test (`background.py`) knows nothing "
             "about positions, so this is an independent check of what it finds. Only dips that passed the light-curve and catalogue checks are tested.", "",
             "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    lines += ["", f"All searches together: {int((bad < NEAR_DEG).sum())} of {len(bad)} stars with a background jump are closer than {NEAR_DEG:g} "
              f"degrees, against {int((ok < NEAR_DEG).sum())} of {len(ok)} that pass (Fisher's exact test p = {p:.1g}). "
              f"{int((bad < 26).sum())} of the {len(bad)} are within 26 degrees.", "",
              "Limit: most jumps are in the sectors that look close to the ecliptic, so this says what the jumps are as a group; it does not name "
              "the asteroid behind each one."]
    md = RESULTS_DIR / f"background_ecliptic_{args.date}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
