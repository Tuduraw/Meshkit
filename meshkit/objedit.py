"""Small OBJ editor for finished models (0.9.0) that keeps everything else byte-identical in meaning: delete faces, move vertices, add new
vertices / vt / vn / faces to a group. Serialisation renumbers v / vt / vn so every index is defined before use."""
import numpy as np


class Obj:
    def __init__(self, path):
        raw = open(path, 'rb').read(); self.nl = b'\r\n' if b'\r\n' in raw else b'\n'
        self.items = []; nv = nt = nn = 0; grp = None
        self.V = {}  # key -> xyz (only for v, to allow moves)
        for l in raw.split(self.nl):
            if l.startswith(b'v '):
                nv += 1; k = ('o', nv); self.V[k] = np.array([float(x) for x in l.split()[1:4]]); self.items.append(['v', k, l])
            elif l.startswith(b'vt '):
                nt += 1; self.items.append(['vt', ('o', nt), l])
            elif l.startswith(b'vn '):
                nn += 1; self.items.append(['vn', ('o', nn), l])
            elif l.startswith(b'f '):
                refs = []
                for tok in l.split()[1:]:
                    p = tok.split(b'/')
                    a = int(p[0]); assert a > 0
                    t = ('o', int(p[1])) if len(p) > 1 and p[1] else None
                    n = ('o', int(p[2])) if len(p) > 2 and p[2] else None
                    refs.append((('o', a), t, n))
                self.items.append(['f', refs, grp])
            else:
                if l[:2] in (b'g ', b'o '):
                    grp = l[2:].strip().decode()
                self.items.append(['raw', l])
        self.moved = set(); self.cnt = 0

    def faces(self):
        return [i for i, it in enumerate(self.items) if it[0] == 'f']

    def move(self, key, xyz):
        self.V[key] = np.asarray(xyz, float); self.moved.add(key)

    def new_key(self, kind):
        self.cnt += 1; return ('n', kind, self.cnt)

    def delete_faces(self, idxs):
        s = set(idxs)
        for i in s:
            assert self.items[i][0] == 'f'
            self.items[i] = ['del', None, self.items[i][2]]

    def add_block(self, group, verts, uvs, norms, faces):
        """verts/uvs/norms: lists of arrays; faces: list of [(vi, ti, ni), ...] indexing into those lists.
        The block (v, vt, vn and f lines) is inserted right after the last face of `group`."""
        vk = [self.new_key('v') for _ in verts]; tk = [self.new_key('vt') for _ in uvs]; nk = [self.new_key('vn') for _ in norms]
        block = []
        for k, p in zip(vk, verts):
            self.V[k] = np.asarray(p, float); block.append(['v', k, None])
        for k, u in zip(tk, uvs):
            block.append(['vt', k, b'vt %.6f %.6f' % (u[0], u[1])])
        for k, n in zip(nk, norms):
            block.append(['vn', k, b'vn %.6f %.6f %.6f' % tuple(n)])
        for f in faces:
            block.append(['f', [(vk[a], tk[b] if b is not None else None, nk[c] if c is not None else None) for a, b, c in f], group])
        last = max(i for i, it in enumerate(self.items) if it[0] in ('f', 'del') and it[2] == group)
        self.items[last + 1:last + 1] = block

    def save(self, path):
        mv, mt, mn = {}, {}, {}; cv = ct = cn = 0
        for it in self.items:
            if it[0] == 'v': cv += 1; mv[it[1]] = cv
            elif it[0] == 'vt': ct += 1; mt[it[1]] = ct
            elif it[0] == 'vn': cn += 1; mn[it[1]] = cn
        out = []
        fmt = lambda x: ('%.6f' % x).rstrip('0').rstrip('.') if abs(x) > 5e-7 else '0'
        for it in self.items:
            if it[0] == 'del':
                continue
            if it[0] == 'raw':
                out.append(it[1])
            elif it[0] == 'v':
                if it[2] is not None and it[1] not in self.moved:
                    out.append(it[2])
                else:
                    out.append(('v ' + ' '.join(fmt(x) for x in self.V[it[1]])).encode())
            elif it[0] in ('vt', 'vn'):
                out.append(it[2])
            else:
                toks = []
                for v, t, n in it[1]:
                    s = str(mv[v])
                    if t is not None or n is not None:
                        s += '/' + (str(mt[t]) if t is not None else '')
                    if n is not None:
                        s += '/' + str(mn[n])
                    toks.append(s)
                out.append(('f ' + ' '.join(toks)).encode())
        open(path, 'wb').write(self.nl.join(out))
