"""Wing-root junction checks and the fillet fix (0.8.0).

Learnt from vehicleaddonww2's low-wing aircraft (2026-11): in game, a thin line of sky showed where the wing
meets the fuselage when seen from behind or ahead at a low angle. Two shapes cause it:

  * belly slot   - the fuselage underside lies above the wing top across the whole fuselage width at some
                   station (usually just ahead of the trailing edge, where the wing is thin and low while the
                   belly line already rises towards the tail);
  * corner channel - the fuselage tucks in below its widest line (tumblehome), and the air between that
                   flank and the wing top runs from the leading edge to the trailing edge: looking along the
                   root you see straight through it. Real aircraft close it with a wing-root fillet.

Functions work on a Model (parts by name) or, through the *_arrays variants, on plain vertex arrays so an
existing OBJ can be edited line by line (only its `v` lines change).

    from meshkit import wingroot
    rep = wingroot.report(model)                      # {"belly_slots": [...], "corner": {...}}
    moves = wingroot.fillet(model)                    # widens the flank down into the wing (in place)
"""
import numpy as np

FUSELAGE = ("fuselage", "hull")
WING = ("wing",)


# ---------------------------------------------------------------- helpers (arrays)

def _ray_hits(T, o, d, eps=1e-9):
    """distances t>0 at which ray o + t*d hits triangles T (N,3,3)"""
    if len(T) == 0:
        return np.zeros(0)
    v0 = T[:, 0]; e1 = T[:, 1] - v0; e2 = T[:, 2] - v0
    p = np.cross(d, e2); det = (e1 * p).sum(1)
    ok = np.abs(det) > eps
    inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    s = o - v0; u = (s * p).sum(1) * inv
    q = np.cross(s, e1); v = (q * d).sum(1) * inv; t = (q * e2).sum(1) * inv
    m = ok & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (t > 0)
    return t[m]


def tris_of(points, faces):
    """fan-triangulate polygons (lists of point indices) -> (N,3,3)"""
    P = np.asarray(points, float); out = []
    for f in faces:
        for j in range(1, len(f) - 1):
            out.append((f[0], f[j], f[j + 1]))
    return P[np.array(out)] if out else np.zeros((0, 3, 3))


def surface_y(T, x, z, from_above=True):
    """height of the first surface met by a vertical ray at (x, z) (from above or below); None if none"""
    s = 1.0 if from_above else -1.0
    t = _ray_hits(T, np.array([x, 50.0 * s, z]), np.array([0.0, -s, 0.0]))
    return 50.0 * s - s * t.min() if len(t) else None


def root_chord(wing_points, wing_tris=None):
    """(z_trailing, z_leading, y_min, y_max) of the wing at the centre line, or None. Taken from the wing's
    points at |x| < 0.05; a wing without points there (one panel spanning the centre) is probed with vertical
    rays at x = 0 when its triangles are given."""
    W = np.asarray(wing_points, float)
    r = W[np.abs(W[:, 0]) < 0.05]
    if len(r):
        return r[:, 2].min(), r[:, 2].max(), r[:, 1].min(), r[:, 1].max()
    if wing_tris is None or len(W) == 0 or W[:, 0].min() > 0 or W[:, 0].max() < 0:
        return None
    hits = []
    for z in np.arange(W[:, 2].min(), W[:, 2].max() + 1e-9, 0.01):
        t = surface_y(wing_tris, 0.0, z, True); b = surface_y(wing_tris, 0.0, z, False)
        if t is not None and b is not None:
            hits.append((z, b, t))
    if not hits:
        return None
    h = np.array(hits)
    return h[:, 0].min(), h[:, 0].max(), h[:, 1].min(), h[:, 2].max()


# ---------------------------------------------------------------- checks (arrays)

def belly_slots_arrays(TF, TW, chord, step=0.02, max_x=1.6):
    """stations z where air runs between the wing top (or bottom) and the fuselage across the whole width
    -> [(z, "over"|"under", smallest clearance)]"""
    out = []
    for z in np.arange(chord[1], chord[0] - 1e-9, -step):
        for side in (1, -1):
            allair = True; seen = False; mind = 9.0
            for x in np.arange(0.0, max_x, 0.02):
                yw = surface_y(TW, x, z, side == 1)
                if yw is None:
                    break
                t = _ray_hits(TF, np.array([x, -50.0 * side, z]), np.array([0.0, side, 0.0]))
                if len(t) == 0:
                    break
                seen = True
                yf = -50.0 * side + side * t
                if (yf * side <= yw * side + 0.002).any():
                    allair = False; break
                mind = min(mind, float((yf * side - yw * side).min()))
            if seen and allair:
                out.append((round(float(z), 3), "over" if side == 1 else "under", round(mind, 3)))
    return out


def corner_arrays(TF, TW, chord, step=0.04, inset=0.02):
    """air between the fuselage flank (just inside its widest line) and the wing top along the root chord
    -> {"stations": [(z, gap)], "open_fraction": f, "through": bool}"""
    st = []
    for z in np.arange(chord[1] - 0.02, chord[0] + 0.02, -step):
        best = None
        for y in np.arange(chord[2] - 0.2, chord[3] + 1.2, 0.03):
            t = _ray_hits(TF, np.array([5.0, y, z]), np.array([-1.0, 0.0, 0.0]))
            if len(t):
                x = 5.0 - t.min()
                if best is None or x > best:
                    best = x
        if best is None:
            continue
        xw = best - inset
        yt = surface_y(TW, xw, z, True)
        if yt is None:
            continue
        t = _ray_hits(TF, np.array([xw, 50.0, z]), np.array([0.0, -1.0, 0.0]))
        yf = 50.0 - t
        if (yf <= yt + 0.002).any():
            gap = 0.0                       # the flank reaches into the wing here
        else:
            above = yf[yf > yt]
            gap = float(above.min() - yt) if len(above) else 0.0
        st.append((round(float(z), 3), round(gap, 3)))
    if not st:
        return {"stations": [], "open_fraction": 0.0, "through": False}
    op = [g > 0.005 for z, g in st]
    return {"stations": st, "open_fraction": round(sum(op) / len(op), 3), "through": all(op)}


# ---------------------------------------------------------------- fix (arrays)

def fillet_moves_arrays(P, fus_idx, TF, TW, chord, margin=0.03, min_ring=6):
    """Wing-root fillet: on every fuselage cross-section ring inside the root chord, the outer-skin points
    below the ring's widest point and above the wing top are moved out to the widest point's x, and the
    lowest of them down to `margin` below the wing top - the flank then goes straight down into the wing.
    P: all points; fus_idx: indices of the fuselage points (rings = same z). Returns {index: new point}.
    Points at the same position move together (duplicates in an OBJ)."""
    P = np.asarray(P, float)
    idx = np.asarray(sorted(set(fus_idx)))
    zkey = np.round(P[idx, 2], 4)
    moves = {}
    for z in np.unique(zkey):
        if not (chord[0] + 0.02 < z < chord[1] - 0.02):
            continue
        ring = idx[zkey == z]
        if len(ring) < min_ring:
            continue
        for side in (1, -1):
            pts = [i for i in ring if side * P[i, 0] > 0.01]
            # outer skin only: the first fuselage surface met from outside at that height
            outer = []
            for i in pts:
                t = _ray_hits(TF, np.array([side * 5.0, P[i, 1], z]), np.array([-side, 0.0, 0.0]))
                if len(t) and abs((5.0 - t.min()) - side * P[i, 0]) < 0.01:
                    outer.append(i)
            if not outer:
                continue
            w = max(outer, key=lambda i: side * P[i, 0])
            xw, yw = side * P[w, 0], P[w, 1]
            yt = surface_y(TW, side * xw, z, True)
            if yt is None:
                continue
            flank = [i for i in outer if P[i, 1] < yw - 1e-4 and side * P[i, 0] < xw - 0.005 and P[i, 1] > yt - margin]
            if flank:
                flank.sort(key=lambda i: P[i, 1])
                for n, i in enumerate(flank):
                    y = yt - margin if n == 0 else max(P[i, 1], yt - margin)
                    moves[i] = np.array([side * xw, y, P[i, 2]])
                continue
            # no point between the widest line and the wing: the flank segment from the widest point down to
            # the next point still crosses the wing top inboard of the widest line - move that next point
            # straight out, provided it stays hidden inside the wing (above the wing's lower surface) and is
            # not a belly point far inboard (at most 12 cm out)
            below = [i for i in outer if P[i, 1] <= yt - margin and P[i, 1] < yw]
            if not below:
                continue
            nxt = max(below, key=lambda i: P[i, 1])
            yb = surface_y(TW, side * xw, z, False)
            if xw - 0.12 <= side * P[nxt, 0] < xw - 0.005 and yb is not None and P[nxt, 1] >= yb + 0.01:
                moves[nxt] = np.array([side * xw, P[nxt, 1], P[nxt, 2]])
    # carry the move to every point at the same position
    out = {}
    for i, q in moves.items():
        same = np.nonzero(np.linalg.norm(P - P[i], axis=1) < 1e-6)[0]
        for j in same:
            out[int(j)] = q
    return out


# ---------------------------------------------------------------- Model level

def _gather(model, names):
    pts, faces, owner = [], [], []
    for n in model.order:
        if n not in names:
            continue
        for si, sh in enumerate(model.parts[n].shells):
            base = len(pts)
            pts.extend(np.asarray(sh.verts, float))
            for f in sh.faces:
                faces.append([base + int(i) for i in f])
            owner.extend([(n, si, k) for k in range(len(sh.verts))])
    return np.array(pts) if pts else np.zeros((0, 3)), faces, owner


def _setup(model, fuselage, wing):
    fus = [n for n in model.order if n in fuselage]
    wng = [n for n in model.order if n in wing]
    if not fus or not wng:
        return None
    PF, FF, OF = _gather(model, fus)
    PW, FW, _ = _gather(model, wng)
    ch = root_chord(PW, tris_of(PW, FW))
    if ch is None:
        return None
    return PF, FF, OF, tris_of(PF, FF), tris_of(PW, FW), ch


def report(model, fuselage=FUSELAGE, wing=WING):
    """{"belly_slots": [(z, over|under, clearance)], "corner": {...}} - both empty/false when the model has no
    wing crossing the centre line (high wings on pylons, biplanes and flying boats are skipped)."""
    s = _setup(model, fuselage, wing)
    if s is None:
        return {"belly_slots": [], "corner": {"stations": [], "open_fraction": 0.0, "through": False}, "skipped": True}
    PF, FF, OF, TF, TW, ch = s
    return {"belly_slots": belly_slots_arrays(TF, TW, ch), "corner": corner_arrays(TF, TW, ch), "chord": [round(float(v), 3) for v in ch]}


def fillet(model, fuselage=FUSELAGE, wing=WING, margin=0.03):
    """Apply the wing-root fillet in place (see fillet_moves_arrays). Returns the number of points moved."""
    s = _setup(model, fuselage, wing)
    if s is None:
        return 0
    PF, FF, OF, TF, TW, ch = s
    moves = fillet_moves_arrays(PF, range(len(PF)), TF, TW, ch, margin=margin)
    for i, q in moves.items():
        n, si, k = OF[i]
        model.parts[n].shells[si].verts[k] = np.array(q, float)
    return len(moves)


# ---------------------------------------------------------------- existing OBJ files (line-preserving)

def _read_obj_lines(path):
    lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
    V, faces, grp = [], [], None
    for i, l in enumerate(lines):
        if l.startswith("v "):
            q = l.split(); V.append((float(q[1]), float(q[2]), float(q[3])))
        elif l[:2] in ("o ", "g "):
            grp = l[2:].strip()
        elif l.startswith("f "):
            idx = []
            for t in l.split()[1:]:
                a = int(t.split("/")[0]); idx.append(a - 1 if a > 0 else len(V) + a)
            faces.append((i, grp, idx))
    return lines, np.array(V, float), faces


def _plane_dev(P):
    c = P.mean(0); n = np.linalg.svd(P - c)[2][2]
    return float(np.abs((P - c) @ n).max()), n


def _convex(P, n):
    sgn = 0
    for i in range(len(P)):
        cr = np.cross(P[(i + 1) % len(P)] - P[i], P[(i + 2) % len(P)] - P[(i + 1) % len(P)]) @ n
        if abs(cr) < 1e-10:
            continue
        s = 1 if cr > 0 else -1
        if sgn == 0:
            sgn = s
        elif s != sgn:
            return False
    return True


def _ear_clip(P, n):
    idx = list(range(len(P))); tris = []
    def inside(p, a, b, c):
        return all(np.cross(y - x, p - x) @ n >= -1e-12 for x, y in ((a, b), (b, c), (c, a)))
    guard = 0
    while len(idx) > 3 and guard < 1000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = P[i0], P[i1], P[i2]
            if np.cross(b - a, c - b) @ n <= 1e-12:
                continue
            if any(inside(P[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2)); idx.pop(k); break
    tris.append(tuple(idx))
    return tris


def fix_obj_file(src, dst=None, fuselage=FUSELAGE, wing=WING, margin=0.03, planar_tol=0.005):
    """Apply the fillet to an existing OBJ without re-exporting it: only the moved `v` lines change, and faces
    that the move bent (non-planar beyond `planar_tol`, or non-convex) are split into triangles in place
    (their v/vt/vn tokens are kept). Returns a report with the corner state before and after."""
    lines, V, faces = _read_obj_lines(src)
    fk = [f for f in faces if f[1] in fuselage]; wk = [f for f in faces if f[1] in wing]
    if not fk or not wk:
        return {"skipped": True}
    widx = sorted({i for f in wk for i in f[2]}); fidx = sorted({i for f in fk for i in f[2]})
    TF = tris_of(V, [f[2] for f in fk]); TW = tris_of(V, [f[2] for f in wk])
    ch = root_chord(V[widx], TW)
    if ch is None:
        return {"skipped": True}
    before = corner_arrays(TF, TW, ch)
    moves = fillet_moves_arrays(V, fidx, TF, TW, ch, margin=margin)
    V2 = V.copy()
    for i, q in moves.items():
        V2[i] = q
    out = list(lines)
    vline = [i for i, l in enumerate(lines) if l.startswith("v ")]
    for i, q in moves.items():
        out[vline[i]] = "v %.6f %.6f %.6f" % tuple(q)
    split = 0
    moved = set(moves)
    for li, g, idx in faces:
        if len(idx) < 4 or not (set(idx) & moved):
            continue
        P = V2[idx]
        dev, n = _plane_dev(P)
        c0 = sum((np.cross(P[j] - P[0], P[j + 1] - P[0]) for j in range(1, len(P) - 1)), np.zeros(3))
        if n @ c0 < 0:
            n = -n
        if dev <= planar_tol and _convex(P, n):
            continue
        toks = lines[li].split()[1:]
        out[li] = "\n".join("f " + " ".join(toks[k] for k in t) for t in _ear_clip(P, n))
        split += 1
    TF2 = tris_of(V2, [f[2] for f in fk])
    after = corner_arrays(TF2, TW, ch)
    if dst:
        open(dst, "w", encoding="utf-8", newline="\n").write("\n".join(out))
    return {"moved": len(moves), "faces_split": split, "before": {k: before[k] for k in ("open_fraction", "through")},
            "after": {k: after[k] for k in ("open_fraction", "through")}, "belly_slots": belly_slots_arrays(TF2, TW, ch)}
