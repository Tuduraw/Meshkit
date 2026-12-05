"""Split a part (a control surface, a lamp patch, a gun fairing...) out of a closed group of a FINISHED OBJ without
changing the shape (0.9.0, from the tudursvehiclemod WW2 pack's rudders, elevators, ailerons and lamp patches).
region: list of half-spaces (n, d) with inside = n.p - d <= 0. Faces of `group` are clipped against the region; the
inside pieces become new group `part`, outside pieces stay. Each region plane that crosses the solid gets a cap
(section of the group's shell, clipped by the other planes) on both sides, so both shells stay closed when the part
moves. Vertices put on face edges are also inserted into neighbouring faces (no T-junctions)."""
import numpy as np
from .objedit import Obj
EPS = 1e-6

def parse_vt(o):
    T = {}
    for it in o.items:
        if it[0] == 'vt' and it[2] is not None:
            p = it[2].split(); T[it[1]] = np.array([float(p[1]), float(p[2])])
    return T

def poly_split(P, U, n, d):
    """split polygon (P points, U uvs) by plane n.p=d -> (inside(<=0), outside) lists of (p,u)"""
    s = P @ n - d; ins = []; out = []; k = len(P)
    for a in range(k):
        b = (a + 1) % k; pa, pb = P[a], P[b]; ua, ub = U[a], U[b]; sa, sb = s[a], s[b]
        if sa <= EPS: ins.append((pa, ua))
        if sa >= -EPS: out.append((pa, ua))
        if (sa < -EPS and sb > EPS) or (sa > EPS and sb < -EPS):
            t = sa / (sa - sb); p = pa + t * (pb - pa); u = ua + t * (ub - ua)
            ins.append((p, u)); out.append((p, u))
    def clean(L):
        R = []
        for p, u in L:
            if not R or np.linalg.norm(R[-1][0] - p) > 1e-7: R.append((p, u))
        if len(R) > 1 and np.linalg.norm(R[0][0] - R[-1][0]) <= 1e-7: R.pop()
        return R if len(R) >= 3 and area(np.array([p for p, _ in R])) > 1e-10 else []
    return clean(ins), clean(out)

def area(P):
    a = np.zeros(3)
    for j in range(1, len(P) - 1): a += np.cross(P[j] - P[0], P[j + 1] - P[0])
    return np.linalg.norm(a) / 2

def section_loops(polys, n, d):
    """segments of polygons with plane n.p=d chained into loops (list of point arrays)"""
    segs = []
    for P in polys:
        s = P @ n - d; pts = []
        k = len(P)
        for a in range(k):
            b = (a + 1) % k
            if abs(s[a]) <= EPS: pts.append(P[a])
            if (s[a] < -EPS and s[b] > EPS) or (s[a] > EPS and s[b] < -EPS):
                t = s[a] / (s[a] - s[b]); pts.append(P[a] + t * (P[b] - P[a]))
        if len(pts) == 2 and np.linalg.norm(pts[0] - pts[1]) > 1e-7: segs.append((pts[0], pts[1]))
    key = lambda p: tuple(np.round(p, 5))
    adj = {}
    for a, b in segs:
        adj.setdefault(key(a), []).append((key(b), b)); adj.setdefault(key(b), []).append((key(a), a))
    pos = {}
    for a, b in segs: pos[key(a)] = a; pos[key(b)] = b
    used = set(); loops = []
    for a, b in segs:
        e = frozenset((key(a), key(b)))
        if e in used: continue
        used.add(e); loop = [a, b]; cur = key(b); start = key(a); ok = False
        while True:
            nxt = None
            for kk, p in adj.get(cur, []):
                ee = frozenset((cur, kk))
                if ee not in used: nxt = (kk, p, ee); break
            if nxt is None: break
            used.add(nxt[2])
            if nxt[0] == start: ok = True; break
            loop.append(nxt[1]); cur = nxt[0]
        if ok and len(loop) >= 3: loops.append(np.array(loop))
    return loops

def clip_poly(P, planes):
    for n, d in planes:
        U = np.zeros((len(P), 2)); ins, _ = poly_split(P, U, n, d)
        if not ins: return None
        P = np.array([p for p, _ in ins])
    return P

def triangulate(P, nrm):
    """ear clipping of planar polygon P (k,3) with normal nrm; returns index triples CCW about nrm"""
    ax = np.argmax(np.abs(nrm)); i0, i1 = [a for a in range(3) if a != ax]
    Q = P[:, [i0, i1]]; sgn = 1 if nrm[ax] > 0 else -1
    if (i0, i1) == (0, 2): sgn = -sgn
    idx = list(range(len(P)))
    A = sum(Q[idx[j]][0] * Q[idx[(j + 1) % len(idx)]][1] - Q[idx[(j + 1) % len(idx)]][0] * Q[idx[j]][1] for j in range(len(idx)))
    if A * sgn < 0: idx = idx[::-1]
    cr = lambda a, b, c: ((Q[b][0] - Q[a][0]) * (Q[c][1] - Q[a][1]) - (Q[b][1] - Q[a][1]) * (Q[c][0] - Q[a][0])) * sgn
    tris = []; guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1; m = len(idx); found = False
        for j in range(m):
            a, b, c = idx[j - 1], idx[j], idx[(j + 1) % m]
            if cr(a, b, c) <= 1e-12: continue
            inside = False
            for q in idx:
                if q in (a, b, c): continue
                if cr(a, b, q) > 1e-12 and cr(b, c, q) > 1e-12 and cr(c, a, q) > 1e-12: inside = True; break
            if inside: continue
            tris.append((a, b, c)); idx.pop(j); found = True; break
        if not found:
            # drop a degenerate (collinear) vertex
            for j in range(m):
                a, b, c = idx[j - 1], idx[j], idx[(j + 1) % m]
                if abs(cr(a, b, c)) <= 1e-12: idx.pop(j); found = True; break
            if not found: break
    if len(idx) == 3 and cr(*idx) > 1e-12: tris.append(tuple(idx))
    return tris

def split_part(o, group, part, region, cap_uv, cap_planes=None, shell_filter=None, only=None):
    """o: Obj. region: [(n,d)]. cap_uv: (u,v) single texel for caps. Returns stats."""
    T = parse_vt(o)
    fidx = [i for i, it in enumerate(o.items) if it[0] == 'f' and it[2] == group]
    allf = fidx
    if only is not None: fidx = [i for i in fidx if i in only]
    polys = {i: np.array([o.V[r[0]] for r in o.items[i][1]]) for i in fidx}
    region = [(np.asarray(n, float) / np.linalg.norm(n), d / np.linalg.norm(n)) for n, d in region]
    ins_faces = []; out_faces = []; drop = []; newpts = {}
    for i in fidx:
        P = polys[i]; refs = o.items[i][1]
        U = np.array([T[r[1]] if r[1] is not None else np.zeros(2) for r in refs])
        S = np.array([P @ n - d for n, d in region])  # (k, m)
        if (S <= EPS).all():
            ins_faces.append((i, None)); continue
        if (S >= -EPS).all(axis=1).any():
            continue  # fully outside one plane
        cur = [(p, u) for p, u in zip(P, U)]; outs = []
        for n, d in region:
            Pc = np.array([p for p, _ in cur]); Uc = np.array([u for _, u in cur])
            a, b = poly_split(Pc, Uc, n, d)
            if b: outs.append(b)
            cur = a
            if not cur: break
        drop.append(i)
        nref = refs[0][2]
        if cur: ins_faces.append((i, cur))
        for b in outs: out_faces.append((i, b))
        for L in ([cur] if cur else []) + outs:
            for p, u in L:
                k = tuple(np.round(p, 6))
                if not any(np.linalg.norm(p - q) < 1e-6 for q in P): newpts[k] = p
    splitpts = dict(newpts)
    SP = np.array(list(splitpts.values())) if splitpts else np.zeros((0, 3))
    # caps: section of the group's original shell with each region plane, clipped by the others
    caps = []
    allpolys = [polys[i] for i in fidx]
    for k, (n, d) in enumerate(region):
        if cap_planes is not None and k not in cap_planes: continue
        others = [region[j] for j in range(len(region)) if j != k]
        for loop in section_loops(allpolys, n, d):
            if shell_filter is not None and not shell_filter(loop): continue
            C = clip_poly(loop, others)
            if C is None or len(C) < 3 or area(C) < 1e-6: continue
            if len(SP):
                C = np.array([SP[np.argmin(np.linalg.norm(SP - p, axis=1))] if np.linalg.norm(SP - p, axis=1).min() < 3e-4 else p for p in C])
                keepi = [0] + [j for j in range(1, len(C)) if np.linalg.norm(C[j] - C[j - 1]) > 1e-7]
                C = C[keepi]
                if np.linalg.norm(C[0] - C[-1]) <= 1e-7: C = C[:-1]
                if len(C) < 3: continue
            caps.append((C, n))
            for p in C:
                kk = tuple(np.round(p, 6)); newpts.setdefault(kk, p)
    polys.update({i: np.array([o.V[r[0]] for r in o.items[i][1]]) for i in allf if i not in polys})
    return dict(fidx=allf, ins=ins_faces, outs=out_faces, drop=drop, newpts=newpts, caps=caps, T=T, polys=polys, region=region)

def tfix(pieces, newpts):
    """insert new points lying on polygon edges (T-junction repair). pieces: list of (P(list of p), U)"""
    NP = np.array(list(newpts.values())) if newpts else np.zeros((0, 3))
    out = []
    for P, U in pieces:
        RP = []; RU = []; k = len(P)
        for a in range(k):
            b = (a + 1) % k; pa, pb = P[a], P[b]; ua, ub = U[a], U[b]
            RP.append(pa); RU.append(ua)
            if len(NP):
                e = pb - pa; L2 = e @ e
                if L2 < 1e-14: continue
                t = (NP - pa) @ e / L2
                dist = np.linalg.norm(pa + t[:, None] * e - NP, axis=1)
                sel = np.nonzero((t > 1e-5) & (t < 1 - 1e-5) & (dist < 2e-6))[0]
                for j in sel[np.argsort(t[sel])]:
                    RP.append(NP[j]); RU.append(ua + t[j] * (ub - ua))
        out.append((RP, RU))
    return out

class Builder:
    def __init__(self):
        self.V = []; self.U = []; self.N = []; self.F = []; self.vk = {}; self.uk = {}; self.nk = {}
    def v(self, p):
        k = tuple(np.round(p, 6))
        if k not in self.vk: self.vk[k] = len(self.V); self.V.append(np.asarray(p, float))
        return self.vk[k]
    def u(self, t):
        k = tuple(np.round(t, 6))
        if k not in self.uk: self.uk[k] = len(self.U); self.U.append(np.asarray(t, float))
        return self.uk[k]
    def n(self, nv):
        k = tuple(np.round(nv, 4))
        if k not in self.nk: self.nk[k] = len(self.N); self.N.append(np.asarray(nv, float))
        return self.nk[k]
    def face(self, P, U):
        P = [np.asarray(p) for p in P]; a = np.zeros(3)
        for j in range(1, len(P) - 1): a += np.cross(P[j] - P[0], P[j + 1] - P[0])
        nn = a / (np.linalg.norm(a) + 1e-15); ni = self.n(nn)
        self.F.append([(self.v(p), self.u(u), ni) for p, u in zip(P, U)])

def fan_ok(P):
    """mod fans from vertex 0: every fan triangle must face the polygon normal"""
    P = np.asarray(P); a = np.zeros(3)
    for j in range(1, len(P) - 1): a += np.cross(P[j] - P[0], P[j + 1] - P[0])
    for j in range(1, len(P) - 1):
        if np.cross(P[j] - P[0], P[j + 1] - P[0]) @ a < -1e-12: return False
    return True

def rotate_start(P, U):
    """choose a start vertex for which the fan is valid and has no zero-area first triangle where possible"""
    k = len(P)
    best = None
    for s in range(k):
        Q = P[s:] + P[:s]
        if not fan_ok(Q): continue
        tri0 = np.linalg.norm(np.cross(np.asarray(Q[1]) - Q[0], np.asarray(Q[2]) - Q[0]))
        if best is None or tri0 > best[0]: best = (tri0, s)
    s = best[1] if best else 0
    return P[s:] + P[:s], U[s:] + U[:s]

def apply(o, group, part, res, cap_uv, caps=True, part_uv=None):
    T = res['T']; fidx = res['fidx']
    insd = {i: c for i, c in res['ins']}
    keep = []; mov = []
    for i in fidx:
        refs = o.items[i][1]
        P = [res['polys'][i][j] for j in range(len(refs))]; U = [T[r[1]] if r[1] is not None else np.zeros(2) for r in refs]
        if i in insd and insd[i] is None: mov.append((P, U))
        elif i not in res['drop']: keep.append((P, U))
    for i, c in res['ins']:
        if c is not None: mov.append(([p for p, _ in c], [u for _, u in c]))
    if part_uv is not None: mov = [(P, [np.asarray(part_uv)] * len(P)) for P, U in mov]
    for i, b in res['outs']:
        keep.append(([p for p, _ in b], [u for _, u in b]))
    keep = tfix(keep, res['newpts']); mov = tfix(mov, res['newpts'])
    bk = Builder(); bm = Builder()
    for P, U in keep:
        P, U = rotate_start(list(P), list(U)); bk.face(P, U)
    for P, U in mov:
        P, U = rotate_start(list(P), list(U)); bm.face(P, U)
    ncap = 0; capinfo = []
    loops = boundary_loops(bm) if caps else []
    for loop in loops:
        Pl = [bm.V[a] for a in loop]; m = len(Pl)
        lab = []
        for a in range(m):
            p, q = Pl[a], Pl[(a + 1) % m]
            dist = [abs(n @ p - d) + abs(n @ q - d) for n, d in res['region']]
            lab.append(int(np.argmin(dist)) if min(dist) < 2e-4 else -1)
        if -1 in lab: capinfo.append(('unlabelled', lab.count(-1)))
        for k, (n, d) in enumerate(res['region']):
            if k not in lab: continue
            # start after an edge not labelled k
            s0 = next((a for a in range(m) if lab[a] != k), None)
            seq = []
            rng = range(m) if s0 is None else [(s0 + 1 + t) % m for t in range(m)]
            for a in rng:
                if lab[a] == k:
                    if not seq or not np.allclose(seq[-1], Pl[a]): seq.append(Pl[a])
                    seq.append(Pl[(a + 1) % m])
            C = []
            for p in seq:
                if not C or np.linalg.norm(C[-1] - p) > 1e-9: C.append(p)
            if len(C) > 1 and np.linalg.norm(C[0] - C[-1]) < 1e-9: C.pop()
            if len(C) < 3: continue
            C = np.array(C)
            # boundary runs opposite to the cap's outline as seen from outside: reverse for the part's cap
            for sgn, b in ((1, bm), (-1, bk)):
                Q = C[::-1] if sgn > 0 else C
                if convex(Q, sgn * n):
                    Qs, _ = rotate_start([q for q in Q], [np.asarray(cap_uv)] * len(Q)); b.face(Qs, [np.asarray(cap_uv)] * len(Q)); ncap += 1
                else:
                    for t in triangulate(Q, sgn * n):
                        b.face([Q[t[0]], Q[t[1]], Q[t[2]]], [np.asarray(cap_uv)] * 3); ncap += 1
            capinfo.append((k, len(C)))
    o.delete_faces(fidx)
    fb = lambda b: [[(a, c, d) for a, c, d in f] for f in b.F]
    o.add_block(group, bk.V, bk.U, bk.N, fb(bk))
    # new group at the end
    o.items.append(['raw', ('o ' + part).encode()])
    o.items.append(['f', [], part])  # placeholder so add_block finds the group
    idx_ph = len(o.items) - 1
    o.items[idx_ph] = ['del', None, part]
    o.add_block(part, bm.V, bm.U, bm.N, fb(bm))
    return dict(kept=len(bk.F), moved=len(bm.F), caps=ncap, loops=len(loops), capinfo=capinfo)

def boundary_loops(b):
    E = {}
    for f in b.F:
        vs = [a for a, _, _ in f]
        for j in range(len(vs)):
            e = (vs[j], vs[(j + 1) % len(vs)])
            if e[0] != e[1]: E[e] = E.get(e, 0) + 1
    bnd = [e for e in E if (e[1], e[0]) not in E]
    nxt = {}
    for a, c in bnd: nxt.setdefault(a, []).append(c)
    used = set(); loops = []
    for a, c in bnd:
        if (a, c) in used: continue
        loop = [a]; used.add((a, c)); cur = c
        while cur != a:
            loop.append(cur)
            cand = [x for x in nxt.get(cur, []) if (cur, x) not in used]
            if not cand: loop = None; break
            used.add((cur, cand[0])); cur = cand[0]
        if loop: loops.append(loop)
    return loops

def convex(Q, nrm):
    m = len(Q)
    for a in range(m):
        if np.cross(Q[(a + 1) % m] - Q[a], Q[(a + 2) % m] - Q[(a + 1) % m]) @ nrm < -1e-10: return False
    return True


def box(c, lo, hi):
    """axis-aligned box c+lo .. c+hi as half-spaces (inside: n.p - d <= 0)"""
    c = np.asarray(c, float); R = []
    for k in range(3):
        e = np.zeros(3); e[k] = 1
        R.append((e, c[k] + hi[k])); R.append((-e, -(c[k] + lo[k])))
    return R


def hinge_region(a, b, back, up=(0, 1, 0)):
    """region behind a hinge line a->b (a control surface): the half-space behind the hinge (direction `back`, e.g.
    (0,0,-1) for a trailing-edge surface) bounded by the planes through a and b perpendicular to the hinge"""
    a = np.asarray(a, float); b = np.asarray(b, float); t = (b - a) / np.linalg.norm(b - a)
    back = np.asarray(back, float); back = back - (back @ t) * t; back /= np.linalg.norm(back)
    return [(-back, -(back @ a)), (-t, -(t @ a)), (t, t @ b)]


def split_obj(src, dst, group, part, region, cap_uv, caps=True, part_uv=None, only=None):
    """split_part + apply on a file: faces of `group` inside `region` become group `part` (closed with caps on both
    sides unless caps=False; part_uv points the moved faces at one texel, e.g. a lamp colour). Returns the stats."""
    o = Obj(src)
    res = split_part(o, group, part, region, cap_uv, only=only)
    if not res['ins']:
        return dict(moved=0)
    st = apply(o, group, part, res, cap_uv, caps=caps, part_uv=part_uv)
    o.save(dst or src)
    return st
