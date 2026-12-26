"""Checks of a FINISHED tudursvehiclemod vehicle - OBJ + texture + vehicle JSON - for the faults met while finishing
the WW2 pack (0.9.0). Everything works on the files as the mod reads them: faces in file order, one texel per sample,
alpha >= 128 drawn, back faces culled (the mod's vehicle layer culls), the eye at camera_positions.

    from meshkit import addon
    v = addon.load("d4y1.obj", "d4y1.png", "d4y1.json")
    rep = addon.audit(v)                  # every check below, as one JSON-able dict
    addon.seats(v)        # view from every seat: share of the view in the seat's direction that is blocked, headroom,
                          # camera vs seat offset
    addon.nav_lights(v)   # can each nav light be seen from outside? near a muzzle / weapon part? on its own side?
    addon.glass_uv(v)     # glass panes whose UV collapsed onto one body-coloured texel (a body triangle in the glass)
    addon.shells_behind_glass(v)   # opaque inner layers 3-80 cm behind glazing (block the view from the seat)
    addon.centre_frames(v)         # windscreen fronts folded at the centreline / framed at the centreline
    addon.muzzles(v)      # firing positions behind the muzzle (inside the barrel) or far from any surface
    addon.parts(v)        # part names the JSON uses that the OBJ lacks
    addon.glass_sills(v)  # glass that does not sit on the skin: the cockpit cut reaches past it (0.10.0)
    addon.turret_support(v)   # turret base with no hull under it (0.10.0)
    addon.creases(v)      # diagonal creases on lofted skins (shapecheck, 0.10.0)
    addon.interior(v)     # interior plates poking out through the skin (shapecheck, 0.10.0)

Command line: python -m meshkit audit FILE.obj --texture FILE.png --json FILE.json [--only seats,nav,...] [-o OUT.json]
The guide's chapter 13 says what each finding means and how it was fixed in the pack."""
import json
import math
import re
import os
from collections import Counter, defaultdict

import numpy as np

AIRCRAFT_KINDS = ("fighter", "bomber", "recon", "seaplane", "flyingboat", "aircraft")
LAND_KINDS = ("tank", "spg", "car", "truck", "apc", "halftrack", "machinery")
PART_KEYS = ("weapon_parts", "toggle_parts", "spinning_parts", "elevator_parts", "rudder_parts", "steering_wheel_parts",
             "nav_light_parts", "ammo_parts", "searchlight_parts")
EYE_ABOVE_SEAT = 1.17          # an aircraft seat's camera sits this far above offset_y (entity_height 0.7)


# ------------------------------------------------------------------------------------------------ loading
class Vehicle:
    """faces in file order: F[i] = {'group', 'v': [vertex idx], 'vt': [uv idx]}; triangles T (fan from vertex 0,
    as the mod draws) with their face index, group, UVs and normals; the texture's alpha; the JSON."""

    def __init__(self, obj, texture=None, js=None):
        self.path = obj
        V, VT, F = [], [], []
        g = None
        for line in open(obj, encoding="utf-8", errors="replace"):
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                VT.append([float(x) for x in line.split()[1:3]])
            elif line.startswith(("g ", "o ")):
                g = line.split(None, 1)[1].strip() if len(line.split()) > 1 else ""
            elif line.startswith("f "):
                vs, ts = [], []
                for tok in line.split()[1:]:
                    p = tok.split("/")
                    vs.append(int(p[0]) - 1)
                    ts.append(int(p[1]) - 1 if len(p) > 1 and p[1] else -1)
                F.append({"group": g, "v": vs, "vt": ts if all(t >= 0 for t in ts) else []})
        self.V = np.array(V, float); self.VT = np.array(VT, float) if VT else np.zeros((0, 2)); self.F = F
        self.tex_path = texture if texture and os.path.exists(texture) else None
        if texture and os.path.exists(texture):
            from PIL import Image
            self.tex = np.asarray(Image.open(texture).convert("RGBA"))
        else:
            self.tex = np.full((1, 1, 4), 255, np.uint8)
        self.A = self.tex[..., 3]
        self.j = json.load(open(js, encoding="utf-8")) if js else {}
        self.kind = os.path.basename(os.path.dirname(os.path.abspath(js))) if js else ""
        tris, fid, uvs = [], [], []
        for i, f in enumerate(F):
            v = f["v"]
            if len(v) < 3:
                continue
            for q in range(1, len(v) - 1):
                tris.append(self.V[[v[0], v[q], v[q + 1]]]); fid.append(i)
                uvs.append(self.VT[[f["vt"][0], f["vt"][q], f["vt"][q + 1]]] if f["vt"] else np.zeros((3, 2)))
        self.T = np.array(tris); self.fid = np.array(fid); self.UV = np.array(uvs)
        self.tg = np.array([F[i]["group"] or "" for i in fid])
        N = np.cross(self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0])
        self.N = N / (np.linalg.norm(N, axis=1)[:, None] + 1e-15); self.C = self.T.mean(1)

    # -- texture
    def alpha_at(self, uv):
        h, w = self.A.shape
        uv = np.atleast_2d(uv)
        x = np.clip((uv[:, 0] * w).astype(int), 0, w - 1); y = np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1)
        return self.A[y, x]

    def rgba_at(self, uv):
        h, w = self.A.shape
        x = min(max(int(uv[0] * w), 0), w - 1); y = min(max(int((1 - uv[1]) * h), 0), h - 1)
        return self.tex[y, x]

    def face_texels(self, i):
        """texels inside face i's UV polygon (row, col arrays) - a single texel when the UV collapsed"""
        f = self.F[i]
        if not f["vt"]:
            return None
        h, w = self.A.shape
        uv = self.VT[f["vt"]] * [w, h]; uv[:, 1] = h - uv[:, 1]
        x0, y0 = np.floor(uv.min(0)).astype(int); x1, y1 = np.ceil(uv.max(0)).astype(int) + 1
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            return None
        ys, xs = np.mgrid[y0:y1, x0:x1]; cx = xs + 0.5; cy = ys + 0.5
        inside = np.zeros(cx.shape, bool)
        n = len(uv)
        for k in range(n):               # even-odd fill of the UV polygon at texel centres
            (ax, ay), (bx, by) = uv[k], uv[(k + 1) % n]
            cond = (ay > cy) != (by > cy)
            xi = ax + (cy - ay) * (bx - ax) / (by - ay + 1e-12)
            inside ^= cond & (cx < xi)
        if not inside.any():
            c = uv.mean(0); r = int(min(max(c[1], 0), h - 1)); q = int(min(max(c[0], 0), w - 1))
            return np.array([r]), np.array([q])
        return ys[inside], xs[inside]

    def face_alpha_class(self, i):
        """'glass' (most texels 0 < a < 250), 'clear' (a = 0), 'opaque' or None"""
        r = self.face_texels(i)
        if r is None:
            return None
        a = self.A[r[0], r[1]]
        if ((a > 0) & (a < 250)).mean() > 0.5:
            return "glass"
        if (a == 0).mean() > 0.5:
            return "clear"
        return "opaque"

    # -- JSON
    def seats(self):
        return self.j.get("seats", [])

    def eye(self, si):
        cs = [c for c in self.seats()[si].get("camera_positions", []) if not c.get("force_camera")]
        return np.array([cs[0]["x"], cs[0]["y"], cs[0]["z"]], float) if cs else None

    def eyes(self):
        return np.array([e for e in (self.eye(i) for i in range(len(self.seats()))) if e is not None])

    def is_aircraft(self):
        return self.kind in AIRCRAFT_KINDS or str(self.j.get("entity_type", "")).endswith("aircraft")

    def moving_groups(self):
        s = set()
        for k in PART_KEYS:
            for e in self.j.get(k, []) or []:
                if isinstance(e, dict) and "part" in e:
                    s.add(e["part"])
                    s.update(e.get("child_parts", []) or [])
        return s

    def muzzle_points(self):
        out = []
        for w in self.j.get("weapons", []) or []:
            for o in w.get("offsets", []) or []:
                if "x" in o:
                    out.append((w.get("weapon_name", ""), np.array([o["x"], o["y"], o["z"]], float), o.get("linked_part")))
        return out

    # -- rays
    def trace(self, origin, dirs, exclude=(), limit=15.0, any_face=False):
        """first hit along each ray that the mod would draw: a face turned towards the origin (any_face: either side,
        for 'is this point hidden from outside'), at a texel with alpha >= 128 (passes through clear texels).
        Returns (distance (inf if none), triangle index (-1))."""
        origin = np.asarray(origin, float); D = np.atleast_2d(np.asarray(dirs, float))
        m = ~np.isin(self.tg, list(exclude))
        if not any_face:
            m &= np.einsum("nk,nk->n", self.N, self.C - origin) < 0
        idx = np.nonzero(m)[0]; T = self.T[idx]
        O = np.repeat(origin[None], len(D), 0); tot = np.zeros(len(D))
        res_t = np.full(len(D), np.inf); res_i = np.full(len(D), -1); act = np.arange(len(D))
        for _ in range(6):
            if not len(act) or not len(T):
                break
            t, i = _cast(T, O[act], D[act])
            nxt = []
            for r, tt, ii in zip(act, t, i):
                if not np.isfinite(tt) or tot[r] + tt > limit:
                    continue
                k = idx[ii]; P = O[r] + D[r] * tt
                w = _bary(self.T[k], P); a = self.alpha_at(w @ self.UV[k])[0]
                if a >= 128:
                    res_t[r] = tot[r] + tt; res_i[r] = k
                else:
                    tot[r] += tt + 1e-4; O[r] = P + D[r] * 1e-4; nxt.append(r)
            act = np.array(nxt, int)
        return res_t, res_i


def load(obj, texture=None, js=None):
    return Vehicle(obj, texture, js)


def _cast(T, O, D, chunk=192):
    v0 = T[:, 0]; e1 = T[:, 1] - v0; e2 = T[:, 2] - v0
    tb = np.full(len(O), np.inf); ib = np.full(len(O), -1)
    for a in range(0, len(O), chunk):
        o = O[a:a + chunk, None, :]; d = D[a:a + chunk, None, :]
        p = np.cross(d, e2[None]); det = np.einsum("rnk,nk->rn", p, e1)
        ok = np.abs(det) > 1e-12; inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
        s = o - v0[None]; u = np.einsum("rnk,rnk->rn", s, p) * inv
        q = np.cross(s, e1[None]); v = np.einsum("rnk,rnk->rn", d, q) * inv
        t = np.einsum("nk,rnk->rn", e2, q) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        t = np.where(hit, t, np.inf); k = t.argmin(1)
        tb[a:a + len(o)] = t[np.arange(len(o)), k]; ib[a:a + len(o)] = np.where(np.isfinite(tb[a:a + len(o)]), k, -1)
    return tb, ib


def _bary(tri, P):
    a, b, c = tri; v0 = b - a; v1 = c - a; v2 = P - a
    d00 = v0 @ v0; d01 = v0 @ v1; d11 = v1 @ v1; d20 = v2 @ v0; d21 = v2 @ v1; den = d00 * d11 - d01 * d01
    if abs(den) < 1e-15:
        return np.array([1 / 3, 1 / 3, 1 / 3])
    vv = (d11 * d20 - d01 * d21) / den; ww = (d00 * d21 - d01 * d20) / den
    return np.array([1 - vv - ww, vv, ww])


def _cone(d, half, n=7):
    d = np.asarray(d, float); d = d / np.linalg.norm(d)
    a = np.cross(d, [0, 1, 0]) if abs(d[1]) < 0.9 else np.cross(d, [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(a, d)
    out = []
    for p in np.linspace(-half, half, n):
        for y in np.linspace(-half, half, n):
            if p * p + y * y > half * half * 1.05:
                continue
            pr, yr = math.radians(p), math.radians(y)
            out.append(math.cos(pr) * (math.cos(yr) * d + math.sin(yr) * a) + math.sin(pr) * b)
    return np.array(out)


def _view_dirs(d, half=35, pitch=(-10, 30), n=9):
    d = np.asarray(d, float); d = d / np.linalg.norm(d)
    a = np.cross(d, [0, 1, 0]); a /= np.linalg.norm(a); up = np.cross(a, d)
    out = []
    for p in np.linspace(pitch[0], pitch[1], n):
        for y in np.linspace(-half, half, n):
            pr, yr = math.radians(p), math.radians(y)
            out.append(math.cos(pr) * (math.cos(yr) * d + math.sin(yr) * a) + math.sin(pr) * up)
    return np.array(out)


def _key(p):
    return tuple(np.round(np.asarray(p) * 1000).astype(int))


def _area(P):
    a = np.zeros(3)
    for j in range(1, len(P) - 1):
        a += np.cross(P[j] - P[0], P[j + 1] - P[0])
    return np.linalg.norm(a) / 2


def _canopy(g):
    return g in ("canopy_fixed", "canopy") or g.startswith("$canopy")


# ------------------------------------------------------------------------------------------------ seats
def seat_direction(v, si):
    """the way a seat looks: pilots / drivers / captains forward (+z); a bombardier, nose or bow seat forward; tail
    or rear seats aft; *_l / left seats +x, *_r / right seats -x; otherwise the default_yaw of the seat's turret
    (yaw 0 = +z, -90 = +x)"""
    s = v.seats()[si]; n = s.get("name", "").lower()
    if s.get("driver") or n in ("pilot", "copilot", "captain", "driver"):
        return np.array([0, 0, 1.0])
    if any(k in n for k in ("bombardier", "bomb_aimer", "nose", "bow", "navigator")):
        return np.array([0, 0, 1.0])
    if "tail" in n or "rear" in n:
        return np.array([0, 0, -1.0])
    if n.endswith("_l") or "left" in n:
        return np.array([1.0, 0, 0])
    if n.endswith("_r") or "right" in n:
        return np.array([-1.0, 0, 0])
    for p in v.j.get("weapon_parts", []) or []:
        if p.get("seat_index") == si and "aim_range" in p:
            y = math.radians(p["aim_range"].get("default_yaw", 0))
            return np.array([-math.sin(y), 0, math.cos(y)])
    return np.array([0, 0, 1.0])


def seats(v, limit=15.0):
    """per seat: blocked = share of a 70 x 40 degree view (yaw +-35, pitch -10..30) in the seat's direction that hits a
    drawn surface within `limit` m (the seat's own weapon parts left out); headroom = free distance straight up;
    seat_gap = camera - (offset + 1.17 m up) for aircraft. Flags: 'blocked' (>= 0.5; aircraft and land vehicles - a ship's station inside the superstructure is not flagged), 'low_headroom' (< 0.12 m,
    aircraft), 'seat_far_from_camera' (horizontal gap > 0.5 m or vertical gap > 0.35 m, aircraft)."""
    out = []
    air = v.is_aircraft()
    for si, s in enumerate(v.seats()):
        e = v.eye(si)
        if e is None:
            continue
        d = seat_direction(v, si)
        own = {p["part"] for p in v.j.get("weapon_parts", []) or [] if p.get("seat_index") == si}
        D = _view_dirs(d)
        t, i = v.trace(e, D, exclude=own, limit=limit)
        hit = t < limit
        by = Counter(v.tg[i[hit]]).most_common(3)
        tu, iu = v.trace(e, np.array([[0, 1.0, 0]]), limit=4)
        head = float(tu[0]) if np.isfinite(tu[0]) else None
        gap = (e - np.array([s.get("offset_x", 0), s.get("offset_y", 0), s.get("offset_z", 0)]) - [0, EYE_ABOVE_SEAT, 0])
        flags = []
        if (air or v.kind in LAND_KINDS) and hit.mean() >= 0.5:   # ships' stations sit inside the superstructure
            flags.append("blocked")
        if air and head is not None and head < 0.12:
            flags.append("low_headroom")
        if air and (math.hypot(gap[0], gap[2]) > 0.5 or abs(gap[1]) > 0.35):
            flags.append("seat_far_from_camera")
        out.append(dict(seat=s.get("name", si), eye=np.round(e, 3).tolist(), look=np.round(d, 2).tolist(),
                        blocked=round(float(hit.mean()), 2), blocked_by=[(str(g), int(n)) for g, n in by],
                        headroom=None if head is None else round(head, 3), seat_gap=np.round(gap, 2).tolist(),
                        flags=flags))
    return out


def eye_search(v, si, radius=0.6, step=0.2, move_cost=0.5):
    """a nearby eye with a clearer view in the seat's direction (coarse 0.2 m grid, then 0.1 m around the best),
    kept inside the vehicle (rays along +-x, +-z and down hit something within 4 m) and >= 0.12 m from any face.
    Returns (old eye, old blocked, new eye, new blocked). Look at the view before using it: a gunner should end at
    his window or blister, not between the skin and an inner lining."""
    e0 = v.eye(si); d = seat_direction(v, si)
    own = {p["part"] for p in v.j.get("weapon_parts", []) or [] if p.get("seat_index") == si}
    D = _view_dirs(d, n=7)

    def blocked(e):
        t, _ = v.trace(e, D, exclude=own)
        return float((t < 15).mean())

    def inside(e):
        for dd in ([1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0]):
            t, _ = _cast(v.T, e[None], np.array([dd], float))
            if not t[0] < 4:
                return False
        return float(np.min(np.linalg.norm(v.C - e, axis=1))) >= 0.12

    b0 = blocked(e0)
    best = (b0, e0, b0)
    for st, rng in ((step, np.arange(-2, 3) * step), (step / 2, np.array([-1, 0, 1]) * step / 2)):
        c = best[1]
        for dx in rng:
            for dy in [r for r in rng if r <= step]:
                for dz in rng:
                    e = c + [dx, dy, dz]
                    if np.linalg.norm(e - e0) > radius or not inside(e):
                        continue
                    b = blocked(e); s = b + move_cost * np.linalg.norm(e - e0)
                    if s < best[0]:
                        best = (s, e, b)
    return e0, b0, best[1], best[2]


def shells_behind_glass(v, near=0.03, far=0.8, min_area=0.01):
    """opaque faces lying `near`..`far` behind glazing (rays from 3-5 points of the face, outwards, first meeting a
    glass face from its back): an interior layer under the glass, which the mod draws in the view from the seat. The
    B-29 nose had one (olive, 0.2-0.3 m inside the glazing) that hid most of the pilots' view."""
    E = v.eyes()
    out = defaultdict(list)
    al = {}
    for i in range(len(v.F)):
        c = v.face_alpha_class(i)
        al[i] = c
    keep = np.array([al.get(i) != "clear" for i in v.fid]); TT = v.T[keep]; NN = v.N[keep]
    GL = np.array([al.get(i) == "glass" for i in v.fid])[keep]
    for i, f in enumerate(v.F):
        g = f["group"] or ""
        if len(f["v"]) < 3 or al[i] != "opaque" or g.startswith(("$prop", "nav_light")) or "turret" in g or "gun" in g:
            continue
        if _canopy(g):
            continue
        P = v.V[f["v"]]
        if _area(P) < min_area:
            continue
        n = np.cross(P[1] - P[0], P[2] - P[0]); n /= np.linalg.norm(n) + 1e-12; c = P.mean(0)
        if len(E) and not ((E - c) @ n > 0).any():
            continue                                   # faces no seat: not seen from inside
        pts = [c] + [c + (p - c) * 0.7 for p in P[:4]]
        O = np.array([p - n * 0.004 for p in pts]); D = np.repeat((-n)[None], len(O), 0)
        t, k = _cast(TT, O, D)
        ok = sum(1 for tt, kk in zip(t, k) if near < tt < far and kk >= 0 and GL[kk] and NN[kk] @ (-n) > 0)
        if ok >= 3:
            out[g].append(i)
    return {g: dict(faces=len(ix), first=ix[:8]) for g, ix in out.items()}


# ------------------------------------------------------------------------------------------------ canopy
def glass_uv(v, frame_tol=6, cos_min=0.9, min_area=0.002):
    """outer canopy faces ahead of the first seat whose UV collapsed onto ONE opaque texel of a colour that is
    neither the frame colour (the most common one-texel colour of the fixed canopy) nor clear, and that border a glass
    face turned the same way: a body-coloured triangle in the glass. They appear when faces are rebuilt (a panel
    flattened, a front edge lowered, a quad split) and a new face takes a cap texel. Each hit carries its mirror face
    (x -> -x) and that face's class: a glass mirror makes it a defect for sure (D4Y1); an opaque mirror of the same
    colour is either a solid panel by design or the same defect on both sides (3 of D4Y1's 6) - look before fixing. thin: a quad
    under 9 cm wide, which may be a frame bar in another colour (TBF-1C's arch between windscreen and hood)."""
    E = v.eyes(); e0 = E[0] if len(E) else np.zeros(3)
    h, w = v.A.shape
    cc = Counter()
    for f in v.F:
        if f["group"] == "canopy_fixed" and f["vt"] and len(set(f["vt"])) == 1:
            px = v.rgba_at(v.VT[f["vt"][0]])
            if px[3] == 255:
                cc[tuple(int(x) for x in px[:3])] += 1
    fr = np.array(cc.most_common(1)[0][0]) if cc else None
    info = {}
    for i, f in enumerate(v.F):
        if not _canopy(f["group"] or "") or not f["vt"] or len(f["v"]) < 3:
            continue
        P = v.V[f["v"]]; n = np.cross(P[1] - P[0], P[2] - P[0]); n /= np.linalg.norm(n) + 1e-12
        inner = len(E) and ((E - P.mean(0)) @ n > 0).any()
        uv = v.VT[f["vt"]]
        single = np.ptp(uv[:, 0]) * w < 0.5 and np.ptp(uv[:, 1]) * h < 0.5
        info[i] = (P, n, inner, single, v.face_alpha_class(i))
    emap = defaultdict(list)
    for i, (P, *_r) in info.items():
        for a, b in zip(P, np.roll(P, -1, 0)):
            emap[frozenset((_key(a), _key(b)))].append(i)
    bad = []
    for i, (P, n, inner, single, cls) in info.items():
        if inner or not single or cls != "opaque" or _area(P) < min_area or P.mean(0)[2] < e0[2] + 0.1:
            continue
        L = max(np.linalg.norm(a - b) for a, b in zip(P, np.roll(P, -1, 0)))
        thin = bool(len(P) == 4 and _area(P) / L < 0.09 and L > 2.5 * _area(P) / L)   # may be a frame bar (TBF-1C's arch)
        px = v.rgba_at(v.VT[v.F[i]["vt"][0]])[:3].astype(int)
        if fr is not None and np.abs(px - fr).max() <= frame_tol:
            continue
        nb = {j for a, b in zip(P, np.roll(P, -1, 0)) for j in emap[frozenset((_key(a), _key(b)))] if j != i}
        if any(info[j][4] == "glass" and not info[j][2] and info[j][1] @ n > cos_min for j in nb):
            c = P.mean(0) * [-1, 1, 1]
            mi = next((j for j, (Q, *_r) in info.items() if len(Q) == len(P) and np.linalg.norm(Q.mean(0) - c) < 0.01
                       and j != i), None)
            bad.append(dict(face=i, group=v.F[i]["group"], area=round(float(_area(P)), 3), centre=np.round(P.mean(0), 2).tolist(),
                            rgb=px.tolist(), mirror=mi, mirror_class=None if mi is None else info[mi][4], thin=thin))
    return dict(frame_rgb=None if fr is None else fr.tolist(), faces=bad)


def centre_frames(v):
    """windscreen ahead of the first seat: front glass panels that meet at the centreline at an angle (a front folded
    into two panels: n.x of the panels touching x = 0) and opaque frame boxes lying on the centreline (|x| < 0.035 m).
    The view straight ahead should be one flat panel with no centre frame (guide 13.2). Only frame strips at least
    0.05 m long inside the view band (-10..30 degrees from the eye) count: the short pieces where the top and bottom
    crossbars cross x = 0 do not. The fold is information (glass meeting glass does not block the view); the frame is
    the defect."""
    E = v.eyes()
    if not len(E):
        return {}
    e0 = E[0]
    fold, frames = [], 0
    for i, f in enumerate(v.F):
        g = f["group"] or ""
        if g != "canopy_fixed" or not f["vt"] or len(f["v"]) < 3:
            continue
        P = v.V[f["v"]]
        if P[:, 2].max() < e0[2] + 0.1:
            continue
        n = np.cross(P[1] - P[0], P[2] - P[0]); n /= np.linalg.norm(n) + 1e-12
        cls = v.face_alpha_class(i)
        if cls == "opaque" and np.abs(P[:, 0]).max() < 0.035 and max(np.ptp(P[:, 1]), np.ptp(P[:, 2])) >= 0.05:
            el = np.degrees(np.arctan2(P[:, 1] - e0[1], P[:, 2] - e0[2]))
            if el.min() < 30 and el.max() > -10:      # a post in the view band, not the end of a crossbar
                frames += 1
        if cls == "glass" and n[2] > 0.15 and ((E - P.mean(0)) @ n < 0).all() and (np.abs(P[:, 0]) < 2e-3).sum() >= 2 \
                and P[:, 0].min() > -2e-3 and abs(n[0]) > 0.05 and _area(P) > 0.003:
            fold.append(round(float(n[0]), 2))
    return dict(centre_fold_nx=fold, centre_frame_faces=frames)


# ------------------------------------------------------------------------------------------------ lights
LIGHT_SPEC = {                     # lamp: (direction it must be seen from, half angle, range m, max blocked share)
    "nav_light_l": ((0.71, 0, 0.71), 40, 40, 0.4), "nav_light_r": ((-0.71, 0, 0.71), 40, 40, 0.4),
    "nav_light_mast": ((0, 0.3, 1), 55, 40, 0.4), "nav_light_stern": ((0, 0, -1), 45, 40, 0.4),
    "nav_light_tail": ((0, 0, -1), 0, 8, 0.2), "nav_light_tail_l": ((0.5, 0, -1), 0, 8, 0.2),
    "nav_light_tail_r": ((-0.5, 0, -1), 0, 8, 0.2)}


def _tail_fan(side=0):
    out = []
    for y in np.linspace(-60, 60, 9) if side == 0 else np.linspace(0, 80, 7) * side:
        for p in np.linspace(-15, 15, 4):
            yr, pr = math.radians(y), math.radians(p)
            out.append([math.sin(yr) * math.cos(pr), math.sin(pr), -math.cos(yr) * math.cos(pr)])
    return np.array(out)


def nav_lights(v):
    """per nav_light_parts entry: blocked = share of the directions it must be seen from (aircraft tail light: aft
    +-60 deg sideways, +-15 vertically; side lights: dead ahead to the beam; masthead: ahead and up; stern: aft) that
    meet ANY face (front or back: a lamp inside the rudder is hidden from outside although every face around it turns
    away from it) within the range; distance to the nearest firing position and weapon-part vertex; whether a side
    light sits on its own side (port +x red, starboard -x green). Flags: hidden, near_muzzle (< 0.45 m aircraft tail
    light, < 1 m ships), near_weapon_part, wrong_side, asymmetric (side lights not mirror images, aircraft)."""
    air = v.is_aircraft()
    M = np.array([p for _, p, _ in v.muzzle_points()]) if v.muzzle_points() else np.zeros((0, 3))
    wp = {p["part"] for p in v.j.get("weapon_parts", []) or []}
    out = []; piv = {}
    for e in v.j.get("nav_light_parts", []) or []:
        name = e["part"]; p = np.array([e["pivot_x"], e["pivot_y"], e["pivot_z"]], float); piv[name] = p
        spec = LIGHT_SPEC.get(name)
        if spec is None:
            spec = LIGHT_SPEC["nav_light_l" if p[0] > 0.5 else "nav_light_r" if p[0] < -0.5 else "nav_light_tail"]
        d, half, lim, mx = spec
        if half == 0:
            D = _tail_fan(0 if "tail" not in name or name == "nav_light_tail" else (1 if name.endswith("_l") else -1))
        else:
            D = _cone(d, half)
        t, i = v.trace(p + np.asarray(d) / np.linalg.norm(d) * 0.03, D, exclude=(name,), limit=lim, any_face=True)
        b = float((t < lim).mean())
        dm = float(np.min(np.linalg.norm(M - p, axis=1))) if len(M) else None
        lim_wp = 0.2 if air else 1.0
        near = sorted(g for g in wp if (v.tg == g).any() and np.min(np.linalg.norm(v.T[v.tg == g].reshape(-1, 3) - p, axis=1)) < lim_wp)
        flags = []
        if b > mx:
            flags.append("hidden")
        if dm is not None and ((air and "tail" in name and dm < 0.45) or (not air and dm < 1.0)):
            flags.append("near_muzzle")
        if near:
            flags.append("near_weapon_part")
        side = 1 if name.endswith("_l") else -1 if name.endswith("_r") else 0
        if name in ("nav_light_l", "nav_light_r") and p[0] * side < 0.5:
            flags.append("wrong_side")
        out.append(dict(part=name, pivot=np.round(p, 2).tolist(), blocked=round(b, 2),
                        by=[(str(g), int(n)) for g, n in Counter(v.tg[i[t < lim]]).most_common(2)],
                        muzzle=None if dm is None else round(dm, 2), near=near, flags=flags))
    if air and "nav_light_l" in piv and "nav_light_r" in piv and np.linalg.norm(piv["nav_light_l"] * [-1, 1, 1] - piv["nav_light_r"]) > 0.1:
        for o in out:
            if o["part"] in ("nav_light_l", "nav_light_r"):
                o["flags"].append("asymmetric")
    return out


# ------------------------------------------------------------------------------------------------ weapons / parts
NOT_GUNS = ("bomb", "lb", "kg", "torpedo", "torp", "rocket", "flare", "depth", "mine", "dc_", "_dc", "hedgehog", "hvar",
            "rp3", "missile", "tank", "camera", "catapult", "_cat_", "_cv_", "type95", "mk14", "g7", "550mm", "533mm",
            "_f24", "_f52", "_k24")
# camera / f24 / f52 / k24: recon cameras; _cat_ / _cv_: aircraft launched from a catapult or a deck;
# type95 / mk14 / g7 / 533mm / 550mm: torpedoes


def _yaw_dir(yaw):
    """the mod's yaw (degrees, + = right = -x) as a direction in model space"""
    r = math.radians(yaw or 0.0)
    return np.array([-math.sin(r), 0.0, math.cos(r)])


def muzzles(v, behind_min=0.25, behind_max=2.0, far=0.6):
    """firing positions (weapons[].offsets) of guns that lie BEHIND the muzzle: a ray along the line of fire from the
    firing position meets a face (either side) `behind_min`..`behind_max` m ahead - the bullet appears inside a barrel,
    a gun package or the wing's leading edge and its tracer starts there - or the position is farther than `far` m
    from every surface (the bullet appears in mid-air).
    Line of fire: horizontal, from the pivot of the offset's linked_part (or the weapon's nearest weapon part) to the
    firing position when that is 0.2..8 m long (guns rest at pitch 0, and a mount's pivot may sit well below); otherwise the weapon's aim_range default_yaw (a tail gun fires aft); otherwise
    +z. A gun that traverses (aim_range) only meets its own barrel (linked part / weapon parts) - the hull or the
    rudder in front of a gun at rest is not a defect. Skin running beside the line (a package gun along a nose that
    narrows ahead of it) is not met by the ray and is not reported (0.9.0 used a 5 cm capsule and flagged it).
    Recon cameras, catapult / deck aircraft, depth charges, hedgehogs, stores (weapons with ammo_parts), bombs, rockets,
    torpedoes, flares and drop tanks are skipped."""
    piv, ppiv = defaultdict(list), {}
    for wp in v.j.get("weapon_parts", []) or []:
        if "pivot_x" in wp:
            q = np.array([wp["pivot_x"], wp.get("pivot_y", 0), wp.get("pivot_z", 0)], float)
            piv[wp.get("weapon_name")].append(q); ppiv[wp.get("part")] = q
    groups = set(map(str, v.tg))
    stores = {e.get("weapon_name") for e in v.j.get("ammo_parts", []) or [] if isinstance(e, dict)}
    wdef = {w.get("weapon_name"): w for w in v.j.get("weapons", []) or []}
    own = defaultdict(set)
    for wp in v.j.get("weapon_parts", []) or []:
        own[wp.get("weapon_name")].add(wp.get("part"))
    props = {g for g in groups if g.startswith("$prop")}
    parent = defaultdict(set)                          # barrel part -> its turret part (child_info's parent pivot)
    for wp in v.j.get("weapon_parts", []) or []:
        ci = wp.get("child_info") or {}
        if "parent_pivot_x" in ci:
            pp = np.array([ci["parent_pivot_x"], ci.get("parent_pivot_y", 0), ci.get("parent_pivot_z", 0)], float)
            parent[wp.get("part")] |= {k for k, q in ppiv.items() if np.allclose(q, pp, atol=1e-3)}
    out = []
    for name, p, linked in v.muzzle_points():
        if name in stores or any(k in name.lower() for k in NOT_GUNS) or re.search(r"(^|_)sc\d", name.lower()):
            continue
        w = wdef.get(name, {}); aim = w.get("aim_range") or {}
        mine = ({linked} | parent.get(linked, set())) if linked else own[name]   # this mount only
        excl = (groups - mine) if aim else set(props)      # a gun that traverses: only its own barrel counts
        d = None
        qs = [ppiv[linked]] if linked in ppiv else piv.get(name, [])
        if qs:
            q = min(qs, key=lambda q: np.linalg.norm(p - q))
            h = (p - q) * [1, 0, 1]                        # guns rest at pitch 0: the horizontal part only
            if 0.2 < np.linalg.norm(h) < 8.0:
                d = h / np.linalg.norm(h)                   # a turret gun fires along pivot -> muzzle
        if d is None:
            d = _yaw_dir(aim.get("default_yaw", 0.0)) if aim else np.array([0.0, 0.0, 1.0])
        t, i = v.trace(p + d * 0.02, d[None], exclude=excl, limit=behind_max, any_face=True)
        flags = []; behind = None; grp = None
        if np.isfinite(t[0]) and t[0] + 0.02 >= behind_min:
            behind = round(float(t[0]) + 0.02, 2); grp = str(v.tg[i[0]]); flags.append("behind_muzzle")
        dmin = float(np.min(np.linalg.norm(v.C - p, axis=1)))
        if dmin > far:
            flags.append("far_from_surface")
        if flags:
            out.append(dict(weapon=name, offset=np.round(p, 2).tolist(), dir=np.round(d, 2).tolist(), behind=behind,
                            group=grp, nearest=round(dmin, 2), flags=flags))
    return out


def parts(v):
    """part names the JSON refers to (every *_parts list, child_parts, offsets' linked_part) that no OBJ group has"""
    groups = {f["group"] for f in v.F}
    miss = []
    for k in PART_KEYS:
        for e in v.j.get(k, []) or []:
            if isinstance(e, dict):
                if e.get("part") not in groups:
                    miss.append((k, e.get("part")))
                for c in e.get("child_parts", []) or []:
                    if c not in groups:
                        miss.append((k + ".child_parts", c))
    for w in v.j.get("weapons", []) or []:
        for o in w.get("offsets", []) or []:
            if o.get("linked_part") and o["linked_part"] not in groups:
                miss.append(("weapons.linked_part", o["linked_part"]))
    return miss


# ------------------------------------------------------------------------------------------------ 0.10.0 checks
def glass_sills(v, bin_z=0.05, out=0.015, down=0.012, look=0.25, min_stations=2, hull_share=0.05):
    """Does the glass sit on the skin? (2026-12: the F2A-3's canopy was narrower than the cockpit cut in the
    fuselage, leaving slots and steps either side of it.) The lowest glass point of each 5 cm station and side is
    taken as the sill. A sill is open when the points just outside and just below it (`out` outward, `down` down)
    and the point just inside and below it are all outside every hull solid (shells of at least `hull_share` of the
    largest volume: a window set in the side wall has the wall inside it) and a ray straight
    down from just outside it travels more than `look` before meeting anything: the cut reaches past the glass.
    A run of open sills is reported when it has `min_stations` stations or more (a single station is usually a
    frame band painted opaque, not a slot). Candidates for a look: the windscreen of an open cockpit and a dome
    over a gun position stand over their opening on purpose.
    Returns [{'z': [z0, z1], 'side', 'stations', 'sill_y', 'drop'}]; empty is the target. Openings left on purpose
    (an open cockpit, a gun position) have no glass over them and are not looked at."""
    from . import io_obj, shapecheck
    m = io_obj.read_obj(v.path)
    sh = []
    for pn in m.order:
        if pn.startswith("$"):
            continue
        for s_ in m.parts[pn].shells:
            T = shapecheck._tris(s_)
            if len(T):
                vol = abs(float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum()) / 6)
                sh.append((T, vol))
    if not sh:
        return []
    vmax = max(x[1] for x in sh)
    hulls = [T for T, vol in sh if vol >= hull_share * vmax]
    gl = [i for i in range(len(v.F)) if v.face_alpha_class(i) == "glass"]
    if not gl:
        return []
    G = np.array([p for i in gl for p in v.V[v.F[i]["v"]]])
    res = []
    for sgn in (1, -1):
        Q = G[G[:, 0] * sgn > 0.02]
        if not len(Q):
            continue
        zb = np.floor(Q[:, 2] / bin_z).astype(int)
        bad = []
        for b in sorted(set(zb.tolist())):
            q = Q[zb == b]
            s_ = q[np.argmin(q[:, 1])]
            p1 = s_ + np.array([sgn * out, -down, 0.0])
            p2 = s_ + np.array([0.0, -2 * down, 0.0])
            p3 = s_ + np.array([-sgn * out, -2 * down, 0.0])        # just inside and below the sill
            ins = False
            for T in hulls:
                if shapecheck.inside(np.array([p1, p2, p3]), T).any():
                    ins = True                  # on the skin, or a window set in the side wall
                    break
            if ins:
                continue
            o = s_ + np.array([sgn * (out + 0.005), 0.003, 0.0])
            t, _ = v.trace(o, np.array([[0.0, -1.0, 0.0]]), limit=3.0, any_face=True)
            if look < t[0] < np.inf:            # nothing at all below: the glass ends the airframe (a tail cone)
                bad.append((b, float(s_[1]), float(t[0])))
        run = []
        for item in bad + [None]:
            if item is not None and (not run or item[0] == run[-1][0] + 1):
                run.append(item); continue
            if run and len(run) >= min_stations:
                res.append({"z": [round(run[0][0] * bin_z, 2), round((run[-1][0] + 1) * bin_z, 2)],
                            "side": "+x" if sgn > 0 else "-x", "stations": len(run),
                            "sill_y": round(min(r[1] for r in run), 3),
                            "drop": round(max(r[2] for r in run if np.isfinite(r[2])) if any(np.isfinite(r[2]) for r in run) else -1, 3)})
            run = [item] if item is not None else []
    return res


def turret_support(v, gap=0.06, inset=0.95, per_edge=6, above=0.03, min_width=0.5, ships=False):
    """Is there fixed structure right under each turret? (2026-12-19: the M3's turret stood half off the hull
    roof.) For each weapon part that turns (yaw_follow) with no parent, the part's largest shell (the turret body,
    not a barrel or a mantlet hanging lower) is cut by the plane `above` m over its lowest point; the cut's convex outline in plan, pulled in to
    `inset`, is sampled and traced straight down. A sample is unsupported when no fixed face (alpha >= 128, either
    side) lies within `gap` below that plane less `above`. Parts narrower than `min_width` (sponson and pintle guns) are
    left out. Returns [{'part', 'base_y', 'samples', 'unsupported', 'kind', 'centre_drop', 'where': [[x, z, drop]]}].
    kind: 'ok'; 'overhang' (part of the outline over nothing: look - a turret off the roof is a fault, a bustle over
    the engine deck may be real); 'pedestal' (the whole outline stands clear of the deck but the centre rests on a
    pedestal or ring: usual for ships' gun houses and open mounts, check the gap against photos); 'floating' (not
    even the centre rests on anything). Open-topped turrets (wall plates on a floor) and ships' gun houses are checked the same way."""
    from . import io_obj, shapecheck
    et = str(v.j.get("entity_type", ""))
    if not ships and (et.endswith("ship") or et.endswith("submarine")):
        return []
    m = io_obj.read_obj(v.path)
    parents = set()
    for e in v.j.get("weapon_parts", []) or []:
        for c in e.get("child_parts", []) or []:
            parents.add(c)
    moving = v.moving_groups()
    out = []
    for e in v.j.get("weapon_parts", []) or []:
        if not isinstance(e, dict) or not e.get("yaw_follow") or e.get("part") in parents:
            continue
        part = e["part"]
        if part not in m.parts:
            continue
        best = None
        for k_, sh_ in enumerate(m.parts[part].shells):
            T_ = shapecheck._tris(sh_)
            if not len(T_):
                continue
            vol = abs(float(np.einsum("ij,ij->i", T_[:, 0], np.cross(T_[:, 1], T_[:, 2])).sum()) / 6)
            if best is None or vol > best[0]:
                best = (vol, T_, k_)
        if best is None:
            continue
        T = best[1]                         # the turret body: the part's largest shell (not a barrel or a mantlet)
        own = [shapecheck._tris(sh_) for k_, sh_ in enumerate(m.parts[part].shells) if k_ != best[2]]
        # the body itself must not stop the rays: they start inside it
        py = float(T[:, :, 1].min())
        yc = py + above
        pts = []
        for tri in T:
            d = tri[:, 1] - yc
            for i in range(3):
                a_, b_ = tri[i], tri[(i + 1) % 3]
                da, db = d[i], d[(i + 1) % 3]
                if (da <= 0 < db) or (db <= 0 < da):
                    k = da / (da - db)
                    q = a_ + (b_ - a_) * k
                    pts.append((q[0], q[2]))
        if len(pts) < 3:
            continue
        hull = _hull2d(np.array(pts))
        if len(hull) < 3 or min(np.ptp(hull, 0)) < min_width:
            continue
        c = hull.mean(0)
        samp = []
        for i in range(len(hull)):
            a_, b_ = hull[i], hull[(i + 1) % len(hull)]
            for t in np.linspace(0, 1, per_edge, endpoint=False):
                samp.append(c + (a_ + (b_ - a_) * t - c) * inset)
        # support: fixed faces (either side) and the part's own other shells (a pedestal, a ring) - not the body
        fixed = v.T[~np.isin(v.tg, list(moving))]
        S = np.concatenate([fixed] + [o for o in own if len(o)]) if own else fixed
        # start the rays inside the body, well above its base: a gun house sunk into the deck (usual on ships) has
        # the deck surface above its own lowest point
        lift = min(0.5, 0.4 * float(np.ptp(T[:, :, 1])))
        lift = max(lift, above)
        Q = np.array([(x, py + lift, z) for x, z in samp] + [(c[0], py + lift, c[1])], float)
        t_, _ = _cast(S, Q, np.tile([0.0, -1.0, 0.0], (len(Q), 1)))
        drops = list(t_ - lift)
        centre = drops.pop()
        bad = []
        for (x, z), drop in zip(samp, drops):
            if drop > gap:
                bad.append([round(float(x), 2), round(float(z), 2), None if not np.isfinite(drop) else round(float(drop), 3)])
        share = len(bad) / max(len(samp), 1)
        kind = ("ok" if not bad else "floating" if centre > gap else
                "pedestal" if share >= 0.95 else "overhang")
        out.append({"part": part, "base_y": round(py, 3), "samples": len(samp), "unsupported": len(bad),
                    "kind": kind, "centre_drop": None if not np.isfinite(centre) else round(float(centre), 3),
                    "where": bad[:8]})
    return out


def _hull2d(P):
    P = np.unique(np.round(P, 5), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in P[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def creases(v, **kw):
    """shapecheck.creases on the vehicle's OBJ (with its texture): diagonal creases on lofted skins"""
    from . import io_obj, shapecheck
    m = io_obj.read_obj(v.path, texture=getattr(v, "tex_path", None))
    return shapecheck.creases(m, **kw)


def interior(v, **kw):
    """shapecheck.interior_exposed on the vehicle's OBJ: thin plates inside the hull whose corners stand outside.
    Candidates for a look - fairings and strakes rooted in the hull are reported too."""
    from . import io_obj, shapecheck
    m = io_obj.read_obj(v.path, texture=getattr(v, "tex_path", None))
    return shapecheck.interior_exposed(m, **kw)


CHECKS = {"seats": seats, "nav": nav_lights, "glass_uv": glass_uv, "shells": shells_behind_glass,
          "centre_frames": centre_frames, "muzzles": muzzles, "parts": parts,
          "sills": glass_sills, "turrets": turret_support, "creases": creases, "interior": interior}


OPTIONAL = ("creases", "interior")      # slower on ships, and candidates for a look: run when asked for in `only`


def audit(v, only=None):
    """run the checks (all but OPTIONAL, or the names in `only`) - a JSON-able dict"""
    out = {}
    for k, fn in CHECKS.items():
        if only and k not in only:
            continue
        if not only and k in OPTIONAL:
            continue
        out[k] = fn(v)
    return out


def summary(rep):
    """short text lines: only what needs a look"""
    L = []
    for s in rep.get("seats", []):
        if s["flags"]:
            L.append(f"seat {s['seat']}: {', '.join(s['flags'])} (blocked {s['blocked']}, headroom {s['headroom']}, by {s['blocked_by'][:2]})")
    for n in rep.get("nav", []):
        if n["flags"]:
            L.append(f"light {n['part']}: {', '.join(n['flags'])} (blocked {n['blocked']} by {n['by']}, muzzle {n['muzzle']})")
    g = rep.get("glass_uv", {})
    if g and g.get("faces"):
        both = sum(f.get("mirror_class") == "opaque" for f in g["faces"])
        thin = sum(bool(f.get("thin")) for f in g["faces"])
        L.append(f"glass_uv: {len(g['faces'])} body-coloured face(s) in the glazing"
                 + (f" ({both} with an opaque mirror: a solid panel by design, or the same defect on both sides)" if both else "")
                 + (f" ({thin} thin strip(s) under 9 cm: maybe a frame bar painted another colour)" if thin else "")
                 + f", e.g. {g['faces'][0]}")
    for grp, s in (rep.get("shells") or {}).items():
        L.append(f"shell behind glass: {grp} {s['faces']} face(s)")
    c = rep.get("centre_frames") or {}
    if c.get("centre_frame_faces"):
        L.append(f"windscreen centre frame: {c['centre_frame_faces']} face(s) on the centreline in the view (fold n.x {c.get('centre_fold_nx')})")
    for m in rep.get("muzzles", []):
        L.append(f"muzzle {m['weapon']} {m['offset']}: {', '.join(m['flags'])} (behind {m['behind']} in {m['group']}, nearest {m['nearest']})")
    for k, p in rep.get("parts", []):
        L.append(f"missing part {p} ({k})")
    for g in rep.get("sills", []):
        L.append(f"glass sill open {g['side']} z {g['z']} ({g['stations']} stations, sill y {g['sill_y']}, drop {g['drop']} m)")
    for t in rep.get("turrets", []):
        if t["kind"] in ("overhang", "floating"):
            L.append(f"turret {t['part']} {t['kind']}: {t['unsupported']}/{t['samples']} base samples with nothing under them, e.g. {t['where'][:3]}")
    for c in rep.get("creases", []):
        if c["area"] >= 0.15 or c["fold"] >= 25:
            L.append(f"crease {c['part']}#{c['shell']} {c['side']} z {c['z']}: fold {c['fold']} deg, {c['quads']} quads, {c['area']} m2")
    for c in rep.get("interior", []):
        L.append(f"plate pokes out {c['part']}#{c['shell']} at {c['worst']} by {c['poke']} m (look: interior plate, or a fairing rooted in the hull?)")
    return L
