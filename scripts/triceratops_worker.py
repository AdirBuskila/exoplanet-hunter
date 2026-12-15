# AI-assisted (Claude), 15 Dec: runs TRICERATOPS on one prepared dip. Started by 28_triceratops.py in its own environment.
"""python triceratops_worker.py <dip.npz> <result.json> <n_draws> <n_repeats>  (working folder = download cache)"""
import json
import sys
import traceback

import numpy as np


def main(inp, out, n, repeats):
    import triceratops.triceratops as tr
    z = np.load(inp)
    tic, sector = int(z["tic"]), int(z["sector"])
    target = tr.target(ID=tic, sectors=np.array([sector]))
    aps = [np.asarray(target.pix_coords[0][0], float) + z["ap_offsets"]]
    target.calc_depths(float(z["depth"]), aps)                       # PDCSAP flux: neighbours' light already removed
    res = dict(tic=tic, sector=sector, n_stars_possible=int((target.stars["tdepth"] > 0).sum()),
               fluxratio=float(target.stars["fluxratio"].iloc[0]), runs=[])
    for k in range(repeats):
        np.random.seed(k)
        target.calc_probs(z["t"], z["flux"], float(z["err"]), np.array([float(z["p_min"]), float(z["p_max"])]),
                          N=n, parallel=True, verbose=0, exptime=float(z["exptime"]), nsamples=5)
        p = target.probs
        by = p.assign(key=[s if i < 15 else f"neighbour:{j}:{s}" for i, (s, j) in enumerate(zip(p.scenario, p.ID))])
        res["runs"].append(dict(fpp=float(target.FPP), nfpp=float(target.NFPP), degenerate=bool(target.FPP_degenerate),
                                probs={a: float(b) for a, b in by.groupby("key")["prob"].sum().items() if b > 1e-4},
                                tp_rp=float(p["R_p"].iloc[0]), tp_period=float(p["P_orb"].iloc[0])))
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
