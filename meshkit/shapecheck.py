"""Shape checks from the WW2 pack's last review round (2026-12, 0.10.0). They find faults that the shell checks
(check.py) pass and that the owner then saw in game:

    creases(model)            diagonal creases on lofted skins: rings whose points do not line up fore and aft (the
                              F2A-3 fuselage beside the cockpit; every ring must use one angle table)
    interior_exposed(model)   floors, panels and other interior plates that poke out through the skin (B-24 rear floor,
                              B-26 floor, instrument panels of ~30 aircraft)
    rings_of(V)               the rings of a lofted shell, read back from its vertex order (loft() and the OBJ writers
                              keep it), so the checks also work on finished OBJ files
    ring_twist(rings)         the same crease measure on a list of rings BEFORE lofting (use it in build scripts)

Finished vehicles (OBJ + texture + JSON) get two more through addon.py: opening_gaps (cockpit cut wider than the
glass, or glass that stops short of the cut) and turret_support (a turret base with no hull under it).
The guide's chapter 14 says what each finding means and how it was fixed in the pack.

    from meshkit import io_obj, shapecheck
    m = io_obj.read_obj("f2a3.obj", texture="f2a3.png")
    shapecheck.creases(m)                 # [{'part', 'shell', 'z': [z0, z1], 'side', 'fold', 'quads', 'area'}]
    shapecheck.interior_exposed(m)        # [{'part', 'shell', 'centre', 'out', 'poke', 'worst'}]

Command line: python -m meshkit shapecheck FILE.obj [--texture FILE.png] [--fold 12] [-o OUT.json]
"""
import math
from collections import Counter

import numpy as np


# ------------------------------------------------------------------------------------------------ rings
def rings_of(V, tol=1e-3, nmin=6):
    """Rings of a loft, from the vertex order: runs of consecutive vertices that share one z (within tol) and have
    the most common run length n >= nmin. Returns a list of ring runs, each a list of index arrays (one per ring,
    in order along the loft). Tips, caps' centre points and other shells' points break a run."""
    V = np.asarray(V, float)
    if len(V) < 2 * nmin:
        return []
    runs = []
    s = 0
    for i in range(1, len(V) + 1):
        if i == len(V) or abs(V[i, 2] - V[s, 2]) > tol:
            runs.append((s, i))
            s = i
    cnt = Counter(b - a for a, b in runs if b - a >= nmin)
    if not cnt:
        return []
    n = cnt.most_common(1)[0][0]
    out, cur = [], []
    for a, b in runs:
        if b - a == n:
            cur.append(np.arange(a, b))
        else:
            if len(cur) >= 3:
                out.append(cur)
            cur = []
    if len(cur) >= 3:
        out.append(cur)
    return out


def _fold(p, q, r, s, t, u):
    n1 = np.cross(q - p, r - p)
    n2 = np.cross(t - s, u - s)
    l1, l2 = np.linalg.norm(n1), np.linalg.norm(n2)
    if l1 < 1e-10 or l2 < 1e-10:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(n1 @ n2) / (l1 * l2)))))


def quad_fold(a0, a1, b0, b1):
    """Fold (degrees) of the quad a0-a1-b1-b0 across its flatter diagonal. A quad between two parallel rings is
    flat when the two ring edges are parallel; points that slide round the ring between stations twist it, and
    face-flat shading then shows the diagonal as a crease."""
    f1 = _fold(a0, a1, b1, a0, b1, b0)
    f2 = _fold(a0, a1, b0, a1, b1, b0)
    return min(f1, f2)


def ring_twist(rings, fold=12.0, min_edge=0.01):
    """Build-time check of a list of rings (each (n,3), tips skipped): [(segment, point k, fold deg, centre)] for
    every quad folded more than `fold`. Empty is the target. Typical cause: a cut edge, chine or spine point placed
    at a different angle on some rings than on the next; build every ring of one loft from the same angle table."""
    out = []
    R = [np.asarray(r, float).reshape(-1, 3) for r in rings]
    for i in range(len(R) - 1):
        A, B = R[i], R[i + 1]
        if len(A) < 3 or len(B) != len(A):
            continue
        n = len(A)
        for k in range(n):
            k1 = (k + 1) % n
            if np.linalg.norm(A[k1] - A[k]) < min_edge and np.linalg.norm(B[k1] - B[k]) < min_edge:
                continue
            f = quad_fold(A[k], A[k1], B[k], B[k1])
            if f > fold:
                out.append((i, k, round(f, 1), ((A[k] + A[k1] + B[k] + B[k1]) / 4).round(3).tolist()))
    return out


# ------------------------------------------------------------------------------------------------ texture helpers
def _alpha_lookup(model):
    tex = getattr(model, "texture", None)
    uvs = getattr(model, "uvs", None)
    if tex is None or not uvs:
        return None
    A = tex[..., 3] if tex.ndim == 3 and tex.shape[2] == 4 else None
    if A is None:
        return None
    h, w = A.shape

    def alpha(key, bary=None):
        uv = uvs.get(key)
        if uv is None:
            return 255
        uv = np.asarray(uv, float)
        p = uv.mean(0) if bary is None else bary @ uv[:len(bary)]
        x = min(max(int(p[0] * w), 0), w - 1)
        y = min(max(int((1 - p[1]) * h), 0), h - 1)
        return int(A[y, x])
    return alpha


# ------------------------------------------------------------------------------------------------ creases
def creases(model, fold=12.0, max_fold=75.0, min_area=0.003, step_ratio=0.2, size_ratio=0.7, parts=None, skip_open=True, nmin=6):
    """Diagonal creases on lofted shells (rings read back by rings_of). A quad is reported when its fold across
    the diagonal exceeds `fold` degrees (but not `max_fold`: a fold that steep is a step built on purpose - the ramp at
    the end of a cockpit cut, a box corner - not a twist) and its area is at least `min_area` m2. With a texture loaded, quads whose
    faces are all clear (alpha < 128: a cockpit cut, an opening) are skipped, and so are point quadruples that the
    mesh does not join as one quad (a cut region rebuilt with other faces) - the cut's own ramps fold on purpose.
    Returns clusters (one per shell, ring segment run and side) sorted by worst fold:
    {'part', 'shell', 'z': [z0, z1], 'side': '+x'/'-x'/'centre', 'fold', 'quads', 'area'}."""
    alpha = _alpha_lookup(model) if skip_open else None
    hits = []
    for pn in model.order:
        if parts and pn not in parts:
            continue
        for si, sh in enumerate(model.parts[pn].shells):
            V = sh.V()
            runs = rings_of(V, nmin=nmin)
            if not runs:
                continue
            fidx = {}
            for fi, f in enumerate(sh.faces):
                fidx.setdefault(frozenset(f), fi)
            by_vert = {}
            for key, fi in fidx.items():
                for v_ in key:
                    by_vert.setdefault(v_, []).append((key, fi))
            for grp in runs:
                n = len(grp[0])
                for i in range(len(grp) - 1):
                    A, B = grp[i], grp[i + 1]
                    sa = np.linalg.norm(np.ptp(V[A][:, :2], 0))
                    sb = np.linalg.norm(np.ptp(V[B][:, :2], 0))
                    if min(sa, sb) < size_ratio * max(sa, sb):
                        continue                # a taper to a tip (boat ends, spinners): folds by shape, not twist
                    for k in range(n):
                        k1 = (k + 1) % n
                        a0, a1, b0, b1 = V[A[k]], V[A[k1]], V[B[k]], V[B[k1]]
                        if np.linalg.norm(a1 - a0) < 0.01 and np.linalg.norm(b1 - b0) < 0.01:
                            continue
                        f = quad_fold(a0, a1, b0, b1)
                        if f <= fold or f > max_fold:
                            continue
                        if abs(b0[2] - a0[2]) < step_ratio * max(np.linalg.norm(a1 - a0), np.linalg.norm(b1 - b0)):
                            continue            # two rings a step apart: a deck break or a sill, built on purpose
                        area = 0.5 * float(np.linalg.norm(np.cross(b1 - a0, b0 - a1)))
                        if area < min_area:
                            continue
                        ids = {A[k], A[k1], B[k], B[k1]}
                        keys = [fi for key, fi in by_vert.get(A[k], []) + by_vert.get(B[k1], []) if key <= ids]
                        if not keys:
                            continue            # the mesh does not join these points as a quad (a rebuilt cut)
                        if alpha is not None and all(alpha((pn, si, fi)) < 128 for fi in keys):
                            continue
                        c = (a0 + a1 + b0 + b1) / 4
                        hits.append((pn, si, id(grp), i, c, f, area))
    clusters = {}
    for pn, si, g, i, c, f, area in hits:
        side = "centre" if abs(c[0]) < 0.05 else ("+x" if c[0] > 0 else "-x")
        key = (pn, si, g, side)
        e = clusters.setdefault(key, {"part": pn, "shell": si, "side": side, "z": [c[2], c[2]], "y": [c[1], c[1]],
                                      "fold": 0.0, "quads": 0, "area": 0.0, "segs": set()})
        e["z"] = [min(e["z"][0], c[2]), max(e["z"][1], c[2])]
        e["y"] = [min(e["y"][0], c[1]), max(e["y"][1], c[1])]
        e["fold"] = max(e["fold"], f)
        e["quads"] += 1
        e["area"] += area
        e["segs"].add(i)
    out = []
    for e in clusters.values():
        out.append({"part": e["part"], "shell": e["shell"], "side": e["side"],
                    "z": [round(float(v), 2) for v in e["z"]], "y": [round(float(v), 2) for v in e["y"]],
                    "fold": round(float(e["fold"]), 1), "quads": e["quads"], "area": round(float(e["area"]), 3),
                    "segments": len(e["segs"])})
    out.sort(key=lambda r: -r["fold"] * r["area"])
    return out


# ------------------------------------------------------------------------------------------------ interior
_D = np.array([0.5773, 0.5813, 0.5733])
_D = _D / np.linalg.norm(_D)


def _tris(sh):
    V = sh.V()
    T = [(f[0], f[i], f[i + 1]) for f in sh.faces for i in range(1, len(f) - 1)]
    return V[np.array(T)] if T else np.zeros((0, 3, 3))


def inside(points, tris, d=_D, chunk=256):
    """Even-odd ray test: which points are inside the closed triangle soup `tris` (k,3,3)."""
    P = np.atleast_2d(np.asarray(points, float))
    out = np.zeros(len(P), bool)
    if not len(tris):
        return out
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    h = np.cross(d, e2)
    a = (e1 * h).sum(1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1), 0)
    for s0 in range(0, len(P), chunk):
        p = P[s0:s0 + chunk]
        s = p[:, None, :] - v0[None]
        u = f * (s * h).sum(2)
        q = np.cross(s, e1[None])
        v = f * (q @ d)
        t = f * (e2[None] * q).sum(2)
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-7)
        out[s0:s0 + chunk] = hit.sum(1) % 2 == 1
    return out


def _dist_to_tris(P, T):
    """distance from points to the nearest of the triangles' corners, edge midpoints and centroids (cm accuracy on
    the small faces this is used with)"""
    S = np.concatenate([T.reshape(-1, 3), T.mean(1), (T[:, 0] + T[:, 1]) / 2, (T[:, 1] + T[:, 2]) / 2,
                        (T[:, 2] + T[:, 0]) / 2])
    d = np.full(len(P), np.inf)
    for s0 in range(0, len(S), 4000):
        d = np.minimum(d, np.linalg.norm(P[:, None] - S[None, s0:s0 + 4000], axis=2).min(1))
    return d


def _surface_samples(T, n=4):
    """points spread over triangles (barycentric grid, weights by area through repetition of big faces)"""
    w = [(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    W = np.array([(1 - a - b, a, b) for a, b in w])
    P = np.einsum("wk,tkd->twd", W, T).reshape(-1, 3)
    return P


def interior_exposed(model, tags=None, hulls=None, thin=0.2, max_poke=0.6, tol=0.015, hull_share=0.05):
    """Interior plates (floors, instrument panels, bulkheads) whose corners stand outside the skin.
    Interior shells are those with a face tag in `tags` (build time), or - for a finished OBJ without tags - thin
    plates (smallest extent < `thin` x the middle one) whose centre lies inside a hull shell. Hull shells: those
    in `hulls` (part names), else every shell with at least `hull_share` of the largest shell's volume, and (with a
    texture) every shell that is mostly glass.
    A point counts as outside when it is outside every hull shell and more than `tol` from it; shells poking out
    more than `max_poke` (a tailplane through the fuselage, a mast) are not interior and are left out.
    Returns [{'part', 'shell', 'centre', 'out' (points outside), 'poke' (m), 'worst' (point)}]."""
    shells = []
    for pn in model.order:
        for si, sh in enumerate(model.parts[pn].shells):
            T = _tris(sh)
            vol = abs(float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum()) / 6) if len(T) else 0
            shells.append((pn, si, sh, T, vol))
    if not shells:
        return []
    vmax = max(s[4] for s in shells)
    if hulls:
        hull_ids = [i for i, s in enumerate(shells) if s[0] in hulls]
    else:
        hull_ids = [i for i, s in enumerate(shells) if s[4] >= hull_share * vmax]
    # glazing counts as hull: a panel or a sight that stands above the coaming inside the windscreen is in view
    # through the glass, as intended
    alpha = _alpha_lookup(model)
    if alpha is not None:
        for i, (pn, si, sh, T, vol) in enumerate(shells):
            if i in hull_ids or len(sh.faces) < 4:
                continue
            a = [alpha((pn, si, fi)) for fi in range(len(sh.faces))]
            if np.mean([(0 < x < 250) for x in a]) > 0.5:
                hull_ids.append(i)
    out = []
    for i, (pn, si, sh, T, vol) in enumerate(shells):
        if i in hull_ids or len(T) < 4:
            continue
        V = sh.V()
        if tags is not None:
            if not any(t in tags for t in getattr(sh, "tags", []) or []):
                continue
        else:
            ext = np.sort(np.ptp(V, 0))
            if ext[0] > thin * max(ext[1], 1e-6):
                continue
        others = [j for j in hull_ids if j != i]
        if not others:
            continue
        if tags is None and not any(inside(V.mean(0)[None], shells[j][3])[0] for j in others):
            continue
        ins = np.zeros(len(V), bool)
        for j in others:
            ins |= inside(V, shells[j][3])
        if ins.all():
            continue
        OT = np.concatenate([shells[j][3] for j in others])
        P = V[~ins]
        d = _dist_to_tris(P, OT)
        if d.max() <= tol or d.max() > max_poke:
            continue
        k = int(np.argmax(d))
        # share of the plate's area inside the hull: an interior plate is mostly inside with its corners out; a
        # fairing or a strake that is only rooted in the hull (a ventral fin, a fillet) is mostly outside
        S = _surface_samples(T)
        si_ = np.zeros(len(S), bool)
        for j in others:
            si_ |= inside(S, shells[j][3])
        out.append({"part": pn, "shell": si, "centre": V.mean(0).round(3).tolist(), "out": int((d > tol).sum()),
                    "poke": round(float(d.max()), 3), "worst": P[k].round(3).tolist(),
                    "inside_area": round(float(si_.mean()), 2)})
    out.sort(key=lambda r: -r["poke"])
    return out


_H_DIRS = [(1, .013, .007), (-1, .011, -.009), (.009, -1, .013), (.01, .012, 1), (-.008, .011, -1),
           (.7, -.7, .01), (-.7, -.7, .02), (.6, .02, .8), (-.6, .03, -.8), (.02, -.7, .7), (.03, -.7, -.7)]


def _escapes(p, T, dirs):
    """True if a ray from p along one of `dirs` meets none of the triangles T"""
    v0 = T[:, 0]; e1 = T[:, 1] - v0; e2 = T[:, 2] - v0
    for d in dirs:
        h = np.cross(d, e2); a = (e1 * h).sum(1)
        ok = np.abs(a) > 1e-12
        f = np.where(ok, 1.0 / np.where(ok, a, 1), 0)
        s = p - v0
        u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (q @ d); t = f * (e2 * q).sum(1)
        if not (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)).any():
            return True
    return False


def tidy_interior(model, tags=("interior", "panel", "floor", "seat"), outer_tags=("skin", "glass"), log=None):
    """Build-time fix used for the whole WW2 pack (2026-12): an interior shell (a face tag in `tags`) with a point
    that can be seen from outside - a ray along one of 11 horizontal or downward directions meets no shell with an
    `outer_tags` tag - is narrowed about its own centre line and, if that is not enough, moved up or down, the least
    change first (narrowing costs 1 - k, moving 1.5 per metre; up to +-0.25 m, k down to 0.3). An upward escape is
    not counted: that is an open cockpit, seen from above on purpose. Shells that cannot be tucked in are removed
    and logged. log: list that gets (part, tag, change, centre) lines."""
    dirs = [np.array(d, float) / np.linalg.norm(d) for d in _H_DIRS]
    outer = [_tris(sh) for _, p in model.parts.items() for sh in p.shells
             if any(t in outer_tags for t in sh.tags) and len(sh.faces) >= 8]
    if not outer:
        return
    T = np.concatenate(outer)
    for pn, part in model.parts.items():
        keep = []
        for sh in part.shells:
            if not any(t in tags for t in sh.tags):
                keep.append(sh)
                continue
            V = sh.V()
            if not any(_escapes(p, T, dirs) for p in V):
                keep.append(sh)
                continue
            c = V.mean(0); best = None
            combos = sorted(((1 - k) + abs(dy) * 1.5, k, dy)
                            for dy in (0.0, 0.02, -0.02, 0.05, -0.05, 0.1, -0.1, 0.15, -0.15, 0.25, -0.25)
                            for k in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3) if not (k == 1.0 and dy == 0.0))
            for _, k, dy in combos:
                W = V.copy(); W[:, 0] = c[0] + (W[:, 0] - c[0]) * k; W[:, 1] += dy
                if not any(_escapes(p, T, dirs) for p in W):
                    best = (k, dy, W); break
            if best is None:
                for k in (0.8, 0.6, 0.45, 0.3):
                    W = c + (V - c) * k
                    if not any(_escapes(p, T, dirs) for p in W):
                        best = (k, 0.0, W); break
            if best is None:
                if log is not None:
                    log.append((pn, sh.tags[0], "dropped", c.round(2).tolist()))
                continue
            ns = sh.copy()
            ns.verts = [np.asarray(p, float) for p in best[2]]
            keep.append(ns)
            if log is not None:
                log.append((pn, sh.tags[0], "k %.2f dy %+.2f" % best[:2], c.round(2).tolist()))
        part.shells = keep


def report(model, fold=12.0):
    return {"creases": creases(model, fold=fold), "interior": interior_exposed(model)}
