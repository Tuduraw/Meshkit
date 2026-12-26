"""Self test (no Blender, no ww2gen needed):  python tests/selftest.py

Builds the example model, checks it, round-trips it through OBJ and GLB (geometry, UVs, pivots,
refs must survive), renders every view and display mode, and checks that a broken mesh is caught."""
import os
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import meshkit as mk  # noqa: E402
from meshkit import check, view, cli  # noqa: E402


def corners(m):
    out = []
    for p in m.order:
        for si, sh in enumerate(m.parts[p].shells):
            P = sh.V()
            for fi, f in enumerate(sh.faces):
                for k in range(1, len(f) - 1):
                    tri = [f[0], f[k], f[k + 1]]
                    uv = np.asarray(m.uvs[(p, si, fi)])[[0, k, k + 1]] if m.uvs else np.zeros((3, 2))
                    out.append(np.hstack([P[tri].ravel(), uv.ravel()]))
    a = np.round(np.array(out), 4)          # rounded so that sorting pairs the same triangles
    return a[np.lexsort(a.T[::-1])]


def main():
    tmp = tempfile.mkdtemp()
    model, rep = cli.run_script(os.path.join(ROOT, "examples", "light_tank.py"), tmp, render=False)
    assert rep["ok"], rep["issues"][:5]
    ref = corners(model)
    for ext in ("obj", "glb"):
        p = os.path.join(tmp, "light_tank." + ext)
        m2 = mk.load(p)
        r2 = check.report(m2)
        assert r2["issue_count"] == 0, (ext, r2["issues"][:5])
        assert m2.order == model.order, (ext, m2.order)
        c2 = corners(m2)
        assert c2.shape == ref.shape and np.abs(c2 - ref).max() < 2e-4, (ext, np.abs(c2 - ref).max())
        if ext == "glb":
            assert np.allclose(m2.pivots["$turret"], model.pivots["$turret"])
            assert [r[0] for r in m2.refs] == [r[0] for r in model.refs]
            assert m2.texture is not None
        print(ext, "round trip ok", c2.shape[0], "triangles")
    # blender axes round trip
    p = os.path.join(tmp, "zup.obj")
    mk.write_obj(model, p, axes="blender")
    m3 = mk.read_obj(p, axes="blender")
    assert np.abs(corners(m3) - ref).max() < 2e-4
    print("blender-axes round trip ok")
    # every view / mode renders
    for mode in ("texture", "parts", "solid", "tags", "orientation", "xray"):
        img = view.render_view(model, "iso", 200, 140, mode=mode, wire=True)
        assert img.shape == (140, 200, 3) and img.std() > 1, mode
    view.sheet(model, views=view.VIEW_NAMES, W=200, H=140).save(os.path.join(tmp, "all.png"))
    print("render ok")
    # robot kit (meshkit.mech): the concept example must build clean, and the fill ratios must keep
    # the four design languages apart
    mm, mrep = cli.run_script(os.path.join(ROOT, "examples", "mech", "concept_legs.py"), tmp, render=False)
    assert mrep["issue_count"] == 0 and mrep["contact_groups"] == 4, (mrep["issues"][:5], mrep["floating"])
    from meshkit import mech
    fills = {g: mech.fill_ratio(mm, [g]) for g in mm.order}
    assert fills["skeletal"] < 0.12 < fills["faceted"] < fills["fortress"], fills
    lr = mech.limb_report([{"name": "l", "hip": [0, 3, 0], "knee": [0, 1.7, 0.38], "ankle": [0, 0.42, -0.04]}])
    assert 20 < lr[0]["bends"][0] < 40, lr
    print("mech kit ok", {k: round(v, 2) for k, v in fills.items()})
    # a hole and a flipped face must be reported, and show red in orientation mode
    bad = mk.Model("bad"); sh = mk.box(0, 0, 0, 1, 1, 1)
    sh.faces[0] = tuple(reversed(sh.faces[0])); del sh.faces[1]; del sh.tags[1]
    bad.add("a", sh)
    rb = check.report(bad)
    assert not rb["ok"] and rb["issue_count"] > 0
    img = view.render_view(bad, "iso", 200, 140, mode="orientation")
    assert ((img[..., 0] > 200) & (img[..., 1] < 90)).sum() > 50
    print("defect detection ok")
    # floating part
    fl = mk.Model("fl"); fl.add("a", mk.box(0, 0, 0, 1, 1, 1)); fl.add("b", mk.box(3, 0, 0, 1, 1, 1))
    assert check.report(fl)["contact_groups"] == 2
    print("floating detection ok")
    modern_kits()
    seethrough_and_shared_texels()
    machinery_kit()
    vehicle_checks()
    wingroot_checks()
    addon_checks()
    shape_checks_010()
    print("ALL OK", tmp)


def modern_kits():
    """v0.3: planform / fuselage / gear / armor / ship / detail kits and the new checks."""
    import math
    from meshkit import planform as pf, gear, armor as ar
    # planform from published data reproduces area / span / sweep, tips are clipped (no extra ring)
    w = pf.from_published(27.87, 9.45, 40.0, 0.21, 0.0)
    d = pf.describe(w)
    assert abs(d["exposed_area"] - 27.87) < 0.05 and d["span"] == 9.45 and abs(d["le_sweep"] - 40) < 0.1, d
    sh = pf.surface(w)[0]
    assert abs(sh.bbox()[1][0] - 4.725) < 1e-6, sh.bbox()
    assert len(pf.surface(pf.trapezoid(3, 2, 1, 30, 0, x_root=1.0))) == 2      # boom tails -> 2 panels
    # rotate-then-slide offset reproduces the model-space shift
    r = gear.Retraction((0, 1, 0), (1, 0, 0), 90, (0.1, 0.2, -0.3))
    P = np.array([[0.3, 0.2, 0.5]])
    R = mk.rot_axis((1, 0, 0), 90)
    assert np.allclose((P - r.pivot + r.rotate_then_slide_offset()) @ R.T + r.pivot, r(P))
    # glacis angles
    pr = ar.glacis(3.8, 1.2, 1.6, 10, 40, 0.47, -3.8)
    assert abs(ar.angle_of(pr["upper"][2], pr["upper"][3]) - 10) < 1e-6
    # the four modern examples build clean
    sys.path.insert(0, os.path.join(ROOT, "examples", "modern"))
    for name, dims in (("fighter_single", {"length": 15.06, "height": 5.09}), ("fighter_twin", {"length": 21.94, "width": 14.7}),
                       ("mbt_western", {"width": 3.75, "height": 3.0}), ("destroyer_aegis", {"length": 155.3, "width": 20.4})):
        mod = __import__(name)
        m = mod.build()
        rep = check.report(m)
        assert rep["ok"], (name, rep["issues"][:3], rep.get("floating"))
        for k, v in check.compare_size(m, dims).items():
            assert v[3], (name, k, v)
        g = m.props.get("_gear_report")
        if g:
            assert all(g[p]["outside"] == 0 for p in ("$gear_l", "$gear_r", "$gear_n")), (name, g)
        if "_tail_in_nozzles" in m.props:
            assert m.props["_tail_in_nozzles"]["tail"] == 0, m.props["_tail_in_nozzles"]
        print(name, "ok", rep["summary"]["tris"], "tris")
    print("modern kits ok")


def seethrough_and_shared_texels():
    """v0.5: the see-through check finds an opening with nothing behind it, texture_model gives a face that shares
    the texels of an opening texels of its own, hanging_shells finds parts under an airframe."""
    from meshkit import seethrough
    from meshkit.texture import texture_model, hanging_shells
    hole = lambda X, Y, Z: (np.abs(X) < 0.3) & (np.abs(Z) < 0.3) & (Y > 0.99)
    cut = lambda atlas, model: atlas.cut_alpha(hole, tags=["skin"])
    m = mk.Model("box"); m.add("a", mk.box(0, 0.5, 0, 1, 1, 1, tag="skin"))
    texture_model(m, (64, 64))
    assert seethrough.check(m, 8, 120)["open"] == 0
    texture_model(m, (64, 64), paint=cut)            # a hole in the lid, nothing under it: the inside shows
    r = seethrough.check(m, 8, 120)
    assert r["open"] > 0 and r["where"][0]["part"] == "a", seethrough.summary(r)
    # a long plate whose end lies under a thin lid with a hole through it (both skins of the lid, y > 0.98): the
    # plate shares the lid's texels in the plan view (too little of it is hidden to get a chart of its own), so the
    # hole would open the plate too, and in the view from below the plate owns the texels, so the lid's lower skin
    # would stay closed - unless texture_model charts those faces apart
    hole2 = lambda X, Y, Z: (np.abs(X) < 0.3) & (np.abs(Z) < 0.3) & (Y > 0.98)
    cut = lambda atlas, model: atlas.cut_alpha(hole2, tags=["skin"])
    s = mk.Model("shared")
    s.add("lid", mk.box(0, 1.0, 0, 1.0, 0.02, 1.0, tag="skin"))
    s.add("plate", mk.box(4.55, 0.5, 0, 10.0, 0.02, 0.9, tag="skin"))
    at = texture_model(s, (256, 256), paint=cut, fix_shared=False)
    assert ("plate", 0, 2) in at.hijacked(), at.hijacked()          # the plate's top face samples the hole
    bad = seethrough.check(s, 16, 160)["open"]
    at = texture_model(s, (256, 256), paint=cut)
    good = seethrough.check(s, 16, 160)["open"]
    reg = at.regions["top#solo#plate#0"]
    assert not at.hijacked() and at.alpha[reg.y0:reg.y0 + reg.h, reg.x0:reg.x0 + reg.w].min() > 254, at.solo
    # (what is left looks into the 2 cm thick lid through the edge of its hole: a hole cut by texture only has
    # no walls - real openings need a frame, a tub or a liner behind them, see AI_GUIDE 8.2)
    assert bad > 2 * good, (bad, good)
    # hanging_shells: a float under the body is one, a fin on top is not
    h = mk.Model("h")
    h.add("fuselage", mk.box(0, 2.0, 0, 1.0, 1.0, 6.0, tag="body"))
    h.add("float", mk.box(0, 0.4, 0, 0.6, 0.5, 4.0, tag="body"))
    h.add("fin", mk.box(0, 2.9, -2.5, 0.1, 1.0, 0.8, tag="body"))
    hs = hanging_shells(h, tags=("body",))
    assert ("float", 0) in hs and ("fin", 0) not in hs, hs
    print("see-through check / shared texels / hanging shells ok", {"open before": bad, "after": good})


def machinery_kit():
    from meshkit import machinery as mc
    # running gear: nothing overlaps; wheels are dropped rather than squeezed
    L = mc.crawler_layout(2.05, 0.68, 0.27, 0.11, 14, 0.07, 1)
    assert mc.layout_overlaps(L, gap=0.03) == [] and len(L["wheels"]) < 14, L["wheels"]
    # ram: stages from the stroke, leverage, mount search, exact joints
    pivot, axis = (0.0, 1.0, 1.6), (1, 0, 0)
    angles = [-80.0 * i / 24 for i in range(25)]
    assert mc.ram_stages(1.0, 1.6) == (2, True) and mc.ram_stages(1.0, 6.0)[0] > 2
    assert mc.ram_leverage((0, 1.0, 1.6), (0, 6.0, 1.6), pivot, axis, angles) < 1e-6     # through the hinge
    best = mc.ram_mount_search(pivot, axis, angles, [(0, 1.05, z / 10) for z in range(-12, 10)],
                               [(0, y / 4, 1.55) for y in range(12, 28)], min_arm=0.3)
    assert best and best[0][2] == 2 and best[0][5] >= 0.3, best[:1]
    m = mk.Model("rig")
    m.add("$upper", mk.box(0, 0.85, 0, 1.9, 0.3, 3.3, tag="frame"))
    m.add("$mast", mk.box(0, 4.75, 1.75, 0.4, 7.5, 0.3, tag="frame"))
    b, a, n, lmin, lmax, arm = best[0]
    parts = mc.ram(m, "$ram", b, a, 0.2, lmin, lmax)
    joints = [mc.joint("$mast", pivot, axis, channel="mast", parent="$upper", factor=80.0, offset=-80.0)]
    joints += mc.ram_joints(parts, "$upper", b, a, "$mast", axis)
    poses = mc.sweep_poses({"mast": (0.0, 1.0)})
    assert max(mc.ram_drift(joints, poses, [(parts[-1], a, "$mast")]).values()) < 1e-6
    # outriggers: the pad stays up until the beam is out
    mc.outriggers(m, mc.corner_mounts(1.3, -1.6, 0.95, 0.15), 0.9, 0.12, 1.4, 0.74, 0.2, 1.7, 1.8, parent="$upper")
    oj = mc.outriggers(mk.Model("x"), mc.corner_mounts(1.3, -1.6, 0.95, 0.15), 0.9, 0.12, 1.4, 0.74, 0.2, 1.7, 1.8,
                       parent="$upper")
    mats = mc.solve(oj, {"outrigger": 0.5})
    assert abs(mats["$outrigger_fl_leg"][1, 3] - mats["$outrigger_fl"][1, 3]) < 1e-9
    # clamp jaws: hollow where the member passes, open with the channel
    jj = mc.clamp_jaws(m, "$mast", 0.0, 2.35, 0.3, 0.1, 1.05, 1.25, lug_to=(0.12, 1.8))
    closed = mc.posed(m, jj, {"steady": 0.0})
    P = np.vstack([sh.V() for sh in closed.parts["$steady_l"].shells])
    r = np.hypot(P[:, 0], P[:, 2] - 2.35)
    assert r.min() > 0.2, r.min()
    opened = mc.posed(m, jj, {"steady": 1.0})
    assert np.vstack([sh.V() for sh in opened.parts["$steady_l"].shells])[:, 0].min() > P[:, 0].min() + 0.1
    print("machinery kit ok", {"wheels": len(L["wheels"]), "ram": best[0][2:]})



def vehicle_checks():
    """v0.7: crawler tracks placed from the vehicle JSON as the mod does, a track running through the hull, two
    visible faces in different places that share texels."""
    from meshkit import vehicle, texshare
    m = mk.Model("t"); m.add("hull", mk.box(0, 1.0, 0, 1.6, 0.8, 4.0, tag="body"))
    m.add("$track_l", mk.box(1.3, 0, 0, 0.4, 0.05, 0.2, tag="track"))
    path = [{"y": 0.1, "z": 2.0}, {"y": 0.1, "z": -2.0}, {"y": 0.9, "z": -2.0}, {"y": 0.9, "z": 2.0}]
    js = {"crawler_tracks": [{"part": "$track_l", "path": path, "link_spacing": 0.25}]}
    pl = vehicle.track_placements(js["crawler_tracks"][0])
    assert len(pl) == 38, len(pl)
    m2 = vehicle.bake_tracks(m, js)
    assert len(m2.parts["$track_l"].shells) == 38 and len(m.parts["$track_l"].shells) == 1
    assert vehicle.clash(m2, ["$track_l"], ["hull"])["$track_l"]["inside"] == 0
    m3 = mk.Model("t3"); m3.add("hull", mk.box(0.6, 1.0, 0, 1.6, 0.8, 4.0, tag="body"))
    m3.add("$track_l", mk.box(1.0, 0, 0, 0.4, 0.05, 0.2, tag="track"))
    c = vehicle.clash(vehicle.bake_tracks(m3, js), ["$track_l"], ["hull"])["$track_l"]
    assert c["inside"] > 0.1 and c["hits"][0]["part"] == "hull", c
    assert vehicle.select(["$wheel_l1", "$wheel_r1", "hull"], "$wheel_*") == ["$wheel_l1", "$wheel_r1"]
    st = vehicle.parse_states("all;-$track_*;=hull", m3.order)
    assert st[1][1] == {"$track_l"} and st[2][2] == {"hull"}
    # two wheels of one part side by side in X, the inner one half visible behind the outer one: same side-view texels
    w = mk.Model("w")
    w.add("$wheels", mk.cylinder((0.9, 0.5, 0.0), (1.1, 0.5, 0.0), 0.5, n=12, tag="wheel"))
    w.add("$wheels", mk.cylinder((0.6, 0.5, 0.6), (0.8, 0.5, 0.6), 0.5, n=12, tag="wheel"))
    w.uvs = {}                                       # a plain side projection (z, y), as a projection atlas does
    for si, sh in enumerate(w.parts["$wheels"].shells):
        V = sh.V()
        for fi, f in enumerate(sh.faces):
            w.uvs[("$wheels", si, fi)] = [((V[i][2] + 1.0) / 2.5, V[i][1] / 1.2) for i in f]
    w.texture = np.full((128, 128, 4), 255, np.uint8)
    r = texshare.check(w, 24, 200)
    assert r["texels"] > 0 and set(r["by_part"]) == {"$wheels"}, texshare.summary(r)
    print("vehicle json / clash / texshare ok", {"links": len(pl), "inside": c["inside"], "shared": r["texels"]})

def wingroot_checks():
    """an oval fuselage on a low wing: the air under the tucked-in flank runs the whole root chord; the fillet
    closes it, keeps the fuselage closed, and the line-preserving OBJ fix gives the same shape"""
    from meshkit import wingroot
    m = mk.Model("wr")
    rings = [mk.ring_superellipse(0, 1.5, z, 0.5, 0.6, n=12) for z in (-3.0, -1.6, -0.4, 0.4, 1.6, 2.6)]
    m.add("fuselage", mk.loft(rings, tag="body"))
    m.add("wing", mk.box(0, 1.15, 0.0, 6.0, 0.12, 2.0, tag="wing"))
    r = wingroot.report(m)
    assert r["corner"]["through"] and not r["belly_slots"], r["corner"]["open_fraction"]
    tmp = tempfile.mkdtemp(); p0 = os.path.join(tmp, "wr.obj"); p1 = os.path.join(tmp, "wr_fix.obj")
    mk.save(m, p0)
    n = wingroot.fillet(m)
    r2 = wingroot.report(m)
    assert n > 0 and not r2["corner"]["through"], r2["corner"]
    assert check.report(m, contacts=False)["issue_count"] == 0, check.report(m, contacts=False)["issues"][:3]
    f = wingroot.fix_obj_file(p0, p1)
    assert f["moved"] > 0 and f["before"]["through"] and not f["after"]["through"], f
    m3 = mk.load(p1)
    assert check.report(m3, contacts=False)["issue_count"] == 0
    assert not wingroot.report(m3)["corner"]["through"]
    print("wingroot ok", {"moved": n, "open_before": r["corner"]["open_fraction"], "open_after": r2["corner"]["open_fraction"]})


def addon_checks():
    """a finished vehicle (OBJ + JSON): a wall right in front of the pilot's eye is reported as 'blocked' and goes
    away when the wall is split off and hidden; split_obj caps the cut so both pieces stay closed"""
    from meshkit import addon, split
    tmp = tempfile.mkdtemp()
    def quad(L, a, b, c, d):
        L.append((a, b, c, d))
    V, Fs = [], {"body": [], "wall": []}
    def add(g, pts):
        i = len(V); V.extend(pts); Fs[g].append([i + 1, i + 2, i + 3, i + 4])
    # floor under the seat (faces up) and a wall 0.5 m ahead of the eye facing back towards it (-z)
    add("body", [(-1, 0, -2), (-1, 0, 2), (1, 0, 2), (1, 0, -2)])
    add("wall", [(-2, -1, 2.0), (-2, 3, 2.0), (2, 3, 2.0), (2, -1, 2.0)])
    def write(path, groups):
        with open(path, "w") as f:
            for v in V:
                f.write("v %g %g %g\n" % v)
            f.write("vt 0.5 0.5\n")
            for g in groups:
                f.write("g %s\n" % g)
                for q in Fs[g]:
                    f.write("f " + " ".join("%d/1" % k for k in q) + "\n")
    js = os.path.join(tmp, "v.json")
    import json as _json
    _json.dump({"entity_type": "aircraft", "seats": [{"name": "pilot", "offset_x": 0, "offset_y": 0.33, "offset_z": 1.5,
               "camera_positions": [{"x": 0, "y": 1.5, "z": 1.5}]}]}, open(js, "w"))
    a = os.path.join(tmp, "a.obj"); b = os.path.join(tmp, "b.obj")
    write(a, ["body", "wall"]); write(b, ["body"])
    ra = addon.audit(addon.load(a, None, js))
    rb = addon.audit(addon.load(b, None, js))
    assert "blocked" in ra["seats"][0]["flags"], ra["seats"]
    assert "blocked" not in rb["seats"][0]["flags"], rb["seats"]
    assert isinstance(addon.summary(ra), list)
    # muzzles: a fixed gun whose firing position sits 0.5 m behind the barrel tip is reported; at the tip it is not;
    # a gun running beside a skin that narrows ahead of it is not (the ray does not meet it)
    gm = mk.Model("gun")
    gm.add("fuselage", mk.box(0, 1.0, 0, 0.6, 0.6, 4.0, tag="body"))
    gm.add("barrel", mk.box(0.5, 1.0, 2.0, 0.04, 0.04, 1.0, tag="gun"))     # z 1.5 .. 2.5
    gp = os.path.join(tmp, "gun.obj"); mk.save(gm, gp)
    for z, want in ((2.0, True), (2.52, False)):
        gj = os.path.join(tmp, "gun.json")
        _json.dump({"entity_type": "aircraft", "seats": [], "weapons": [{"weapon_name": "m2_fixed",
                    "offsets": [{"x": 0.5, "y": 1.0, "z": z}]}]}, open(gj, "w"))
        got = any("behind_muzzle" in m["flags"] for m in addon.muzzles(addon.load(gp, None, gj)))
        assert got == want, (z, addon.muzzles(addon.load(gp, None, gj)))
    _json.dump({"entity_type": "aircraft", "seats": [], "weapons": [{"weapon_name": "m2_fixed",
                "offsets": [{"x": 0.34, "y": 1.0, "z": 1.0}]}]}, open(gj, "w"))
    assert not addon.muzzles(addon.load(gp, None, gj))       # 4 cm beside the fuselage side, parallel to it
    # split a closed box: the half x > 0 becomes its own part, both halves closed by caps
    m = mk.Model("sp"); m.add("wing", mk.box(0, 0, 0, 2.0, 0.2, 1.0, tag="wing"))
    p0 = os.path.join(tmp, "box.obj"); p1 = os.path.join(tmp, "box_split.obj"); mk.save(m, p0)
    st = split.split_obj(p0, p1, "wing", "aileron", split.box((0, 0, 0), (0.0, -1, -1), (2, 1, 1)), cap_uv=(0.5, 0.5))
    m2 = mk.load(p1)
    assert "aileron" in list(m2.parts) and check.report(m2, contacts=False)["issue_count"] == 0, \
        (st, check.report(m2, contacts=False)["issues"][:3])
    print("addon ok", {"blocked": [ra["seats"][0]["blocked"], rb["seats"][0]["blocked"]], "split": st})


def shape_checks_010():
    """0.10.0: creases on lofted skins (a ring whose side points slid round is found, aligned rings are not),
    interior plates through the skin (found, and tucked in by tidy_interior), a turret off the hull roof, glass
    narrower than the cut under it, a cowl front with its own texels and the engine painted on it, and same-shell
    texel sharing between a cap and a step behind it"""
    import json as _json
    from meshkit import shapecheck, addon, texshare, detail
    from meshkit.texture import texture_model, front_caps, disc_faces
    tmp = tempfile.mkdtemp()

    def rings(slide):
        out = []
        for i, z in enumerate(np.linspace(-3, 3, 9)):
            a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            if slide and i == 4:
                a = a + np.where(np.abs(np.sin(a)) < 0.6, 0.35, 0.0)        # side points slid up on one ring
            out.append(np.c_[0.5 * np.cos(a), 1.0 + 0.6 * np.sin(a), np.full(16, z)])
        return out
    good = mk.Model("g"); good.add("body", mk.loft(rings(False), tag="skin"))
    bad = mk.Model("b"); bad.add("body", mk.loft(rings(True), tag="skin"))
    assert shapecheck.creases(good) == [] and shapecheck.ring_twist(rings(False)) == []
    cb = shapecheck.creases(bad)
    assert cb and abs(cb[0]["z"][0]) < 1.0 and shapecheck.ring_twist(rings(True)), cb
    # round trip through OBJ keeps the ring order, so the check works on finished files too
    pb = os.path.join(tmp, "bad.obj"); mk.save(bad, pb)
    assert shapecheck.creases(mk.load(pb)), "creases lost after OBJ round trip"

    # interior plate: a floor wider than the fuselage at its rear
    fm = mk.Model("f")
    fm.add("body", mk.loft([mk.ring_superellipse(0, 1.0, z, hw, 0.5, n=12) for z, hw in
                            ((2, 0.5), (0, 0.5), (-2, 0.3), (-4, 0.15))], tag="skin"))
    fm.add("body", mk.box(0, 0.75, -1.5, 0.7, 0.02, 2.0, tag="floor"))
    ie = shapecheck.interior_exposed(fm)
    assert ie and ie[0]["poke"] > 0.05, ie
    log = []
    shapecheck.tidy_interior(fm, log=log)
    assert log and shapecheck.interior_exposed(fm) == [], (log, shapecheck.interior_exposed(fm))

    # a turret half off the hull roof (overhang) and one fully on it (ok)
    for dx, want in ((0.0, "ok"), (1.0, "overhang")):
        tm = mk.Model("t")
        tm.add("hull", mk.box(0, 0.6, 0, 2.0, 1.2, 4.0, tag="hull"))
        tm.add("$turret", mk.box(dx, 1.5, 0, 1.4, 0.6, 1.6, tag="turret"))
        tp = os.path.join(tmp, "t.obj"); mk.save(tm, tp)
        tj = os.path.join(tmp, "t.json")
        _json.dump({"entity_type": "tudursvehiclemod:car", "seats": [],
                    "weapon_parts": [{"part": "$turret", "pivot_x": dx, "pivot_y": 1.2, "pivot_z": 0, "yaw_follow": True}]},
                   open(tj, "w"))
        ts = addon.turret_support(addon.load(tp, None, tj))
        assert ts and ts[0]["kind"] == want, (dx, ts)

    # a radial cowl: front cap found on the propeller axis; its faces get their own texels and the engine paint
    cm = mk.Model("c")
    cm.add("body", mk.loft([mk.ring_superellipse(0, 1.5, z, 0.6, 0.6, n=16) for z in (1.5, 0.5, -3.0)], tag="skin"))
    cm.add("body", mk.box(0, 2.2, -0.5, 0.3, 0.3, 0.3, tag="skin"))      # a headrest behind the cowl, front view overlap
    cm.add("$propeller", mk.cylinder((0, 1.5, 1.55), (0, 1.5, 1.8), 0.15, n=8, tag="prop"))
    cm.pivots["$propeller"] = (0, 1.5, 1.7)
    discs = front_caps(cm)
    assert len(discs) == 1 and abs(discs[0][2] - 1.5) < 1e-6, discs
    solo = disc_faces(cm, discs)
    assert solo
    paint = lambda a, m: detail.radial_engine(a, discs, cylinders=9, rows=1, tags=["skin"])
    texture_model(cm, (256, 256), colors={"skin": (90, 110, 70)}, flat={"prop": (40, 40, 40)}, paint=paint)
    r0 = texshare.check(cm, n_views=12, res=200, same_shell_gap=0.25)
    texture_model(cm, (256, 256), colors={"skin": (90, 110, 70)}, flat={"prop": (40, 40, 40)}, paint=paint, solo=solo)
    r1 = texshare.check(cm, n_views=12, res=200, same_shell_gap=0.25)
    # without its own texels the cowl front lends its engine picture to the headrest front behind it
    assert r1["texels"] < r0["texels"], (texshare.summary(r0), texshare.summary(r1))
    assert not any(p["other_hi"][2] > 1.4 for p in r1["pairs"]), texshare.summary(r1)
    dark = (np.abs(cm.texture[..., :3].astype(int) - (24, 24, 26)).sum(-1) < 6).sum()
    assert dark > 50, dark                                   # the engine interior was painted
    print("shape checks 0.10.0 ok", {"crease": cb[0]["fold"], "poke": ie[0]["poke"], "log": log[0][2]})


if __name__ == "__main__":
    main()
