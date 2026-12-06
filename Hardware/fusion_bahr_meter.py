# Fusion 360 Python Script — Bahr_Meter Wearable Watch (110 x 76 x 19 mm Base + 16.2 mm Inverted-Fan Lid)
# When closed: sleek flat watch with small center motor back-cap; fan & light-shield sit safely INSIDE lid.
# When flipped open 90 deg on -X hinge: solid opaque lid back blocks all backlight, and POV LEDs face YOU!

import math
import adsk.core
import adsk.fusion
import traceback

MM = 0.1  # Fusion API internal units are centimeters


def offset_plane(comp, base_plane, world_coord_mm, axis_idx):
    n = base_plane.geometry.normal
    axis_val = [n.x, n.y, n.z][axis_idx]
    sign = 1.0 if axis_val >= 0 else -1.0
    planes = comp.constructionPlanes
    pi = planes.createInput()
    pi.setByOffset(base_plane, adsk.core.ValueInput.createByReal(sign * world_coord_mm * MM))
    return planes.add(pi)


def z_plane(comp, z_mm):
    if abs(z_mm) < 1e-6:
        return comp.xYConstructionPlane
    return offset_plane(comp, comp.xYConstructionPlane, z_mm, 2)


def world_extrude_dist(plane, axis_idx, delta_mm):
    n = plane.geometry.normal
    n_val = [n.x, n.y, n.z][axis_idx]
    return (1.0 if n_val >= 0 else -1.0) * delta_mm


def add_rounded_rect(sk, cx_mm, cy_mm, w_mm, h_mm, r_mm):
    lines = sk.sketchCurves.sketchLines
    arcs = sk.sketchCurves.sketchArcs
    dx = (w_mm / 2.0 - r_mm) * MM
    dy = (h_mm / 2.0 - r_mm) * MM
    cx, cy, r = cx_mm * MM, cy_mm * MM, r_mm * MM

    centers = [
        (cx + dx, cy + dy, 0.0),
        (cx - dx, cy + dy, math.pi / 2.0),
        (cx - dx, cy - dy, math.pi),
        (cx + dx, cy - dy, 1.5 * math.pi),
    ]
    created_arcs = []
    for acx, acy, a0 in centers:
        c_pt = adsk.core.Point3D.create(acx, acy, 0)
        s_pt = adsk.core.Point3D.create(acx + r * math.cos(a0), acy + r * math.sin(a0), 0)
        created_arcs.append(arcs.addByCenterStartSweep(c_pt, s_pt, math.pi / 2.0))

    for i in range(4):
        lines.addByTwoPoints(created_arcs[i].endSketchPoint, created_arcs[(i + 1) % 4].startSketchPoint)


def add_rect(sk, cx_mm, cy_mm, w_mm, h_mm):
    sk.sketchCurves.sketchLines.addCenterPointRectangle(
        adsk.core.Point3D.create(cx_mm * MM, cy_mm * MM, 0),
        adsk.core.Point3D.create((cx_mm + w_mm / 2.0) * MM, (cy_mm + h_mm / 2.0) * MM, 0),
    )


def add_rect_world(sk, x_mm, y_mm, z_mm, w_mm, h_mm, du_axis='x', dv_axis='z'):
    c_model = adsk.core.Point3D.create(x_mm * MM, y_mm * MM, z_mm * MM)
    dx = (w_mm / 2.0 * MM) if du_axis == 'x' else 0.0
    dy = (w_mm / 2.0 * MM) if du_axis == 'y' else (h_mm / 2.0 * MM if dv_axis == 'y' else 0.0)
    dz = (h_mm / 2.0 * MM) if dv_axis == 'z' else 0.0
    corner_model = adsk.core.Point3D.create(c_model.x + dx, c_model.y + dy, c_model.z + dz)
    sk.sketchCurves.sketchLines.addCenterPointRectangle(
        sk.modelToSketchSpace(c_model),
        sk.modelToSketchSpace(corner_model),
    )


def add_circle_world(sk, x_mm, y_mm, z_mm, r_mm):
    c_sk = sk.modelToSketchSpace(adsk.core.Point3D.create(x_mm * MM, y_mm * MM, z_mm * MM))
    sk.sketchCurves.sketchCircles.addByCenterRadius(c_sk, r_mm * MM)


def extrude_prof(comp, prof, dist_mm, op, target_body=None):
    ext = comp.features.extrudeFeatures
    inp = ext.createInput(prof, op)
    inp.setDistanceExtent(False, adsk.core.ValueInput.createByReal(dist_mm * MM))
    if target_body is not None and op == adsk.fusion.FeatureOperations.CutFeatureOperation:
        inp.participantBodies = [target_body]
    return ext.add(inp)


def pick_largest_profile(sk):
    best, best_a = sk.profiles.item(0), -1.0
    for i in range(sk.profiles.count):
        p = sk.profiles.item(i)
        a = p.areaProperties().area
        if a > best_a:
            best_a = a
            best = p
    return best


def pick_outer_ring_profile(sk):
    if sk.profiles.count == 1:
        return sk.profiles.item(0)
    for i in range(sk.profiles.count):
        p = sk.profiles.item(i)
        if p.profileLoops.count >= 2:
            return p
    return pick_largest_profile(sk)


def clear_existing_doc(design, root):
    try:
        tl = design.timeline
        for i in range(tl.count - 1, -1, -1):
            try:
                ent = tl.item(i).entity
                if ent:
                    ent.deleteMe()
            except:
                pass
    except:
        pass
    for col in (root.bRepBodies, root.sketches, root.constructionPlanes):
        for i in range(col.count - 1, -1, -1):
            try:
                col.item(i).deleteMe()
            except:
                pass


def get_part_target(root, name, z_if_part, assembly_ok):
    if assembly_ok:
        try:
            occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
            c = occ.component
            c.name = name
            return c, 0.0, True
        except RuntimeError:
            pass
    return root, z_if_part, False


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox("Open a Fusion 360 Design document first.")
            return
        design.designType = adsk.fusion.DesignTypes.ParametricDesignType
        root = design.rootComponent

        clear_existing_doc(design, root)

        NEW = adsk.fusion.FeatureOperations.NewBodyFeatureOperation
        JOIN = adsk.fusion.FeatureOperations.JoinFeatureOperation
        CUT = adsk.fusion.FeatureOperations.CutFeatureOperation

        # ============================================================
        # 1. WATCH BASE (110 x 76 x 24 mm, R6.5, 2.5mm walls, 3mm floor -> 21mm inner height for 2 tiers!)
        # ============================================================
        base, z0, assembly_ok = get_part_target(root, "01_Watch_Base", 0.0, True)
        L, W, RC, WALL, H, FLOOR = 110.0, 76.0, 6.5, 2.5, 24.0, 3.0

        sk = base.sketches.add(z_plane(base, z0))
        add_rounded_rect(sk, 0, 0, L, W, RC)
        b_base = extrude_prof(base, pick_largest_profile(sk), FLOOR, NEW).bodies.item(0)
        b_base.name = "01_Watch_Base"

        p_z3 = z_plane(base, z0 + FLOOR)
        sk_w = base.sketches.add(p_z3)
        add_rounded_rect(sk_w, 0, 0, L, W, RC)
        add_rounded_rect(sk_w, 0, 0, L - 2 * WALL, W - 2 * WALL, RC - WALL)
        extrude_prof(base, pick_outer_ring_profile(sk_w), H - FLOOR, JOIN, b_base)

        # Real 22.4mm Watch Strap Lugs on +/-Y
        for x_start in (-15.2, 11.2):
            p_lug = offset_plane(base, base.yZConstructionPlane, x_start, 0)
            sk_lug = base.sketches.add(p_lug)
            for sgn in (-1.0, 1.0):
                add_rect_world(sk_lug, x_start, sgn * 41.0, z0 + 4.5, 7.0, 9.0, 'y', 'z')
                add_circle_world(sk_lug, x_start, sgn * 44.0, z0 + 4.5, 4.5)
            d_x = world_extrude_dist(p_lug, 0, +4.0)
            for i in range(sk_lug.profiles.count):
                extrude_prof(base, sk_lug.profiles.item(i), d_x, JOIN, b_base)

        for x_face, delta_x in ((-11.2, -2.5), (11.2, +2.5)):
            pl = offset_plane(base, base.yZConstructionPlane, x_face, 0)
            sk_h = base.sketches.add(pl)
            for sgn in (-1.0, 1.0):
                add_circle_world(sk_h, x_face, sgn * 44.0, z0 + 4.5, 1.0)
            d_cut = world_extrude_dist(pl, 0, delta_x)
            for i in range(sk_h.profiles.count):
                extrude_prof(base, sk_h.profiles.item(i), d_cut, CUT, b_base)

        # Real Rounded Barrel Hinge Knuckles on -X: pin axis at (X=-57.5, Z=19.0)
        for y_start in (-15.5, 9.5):
            p_hk = offset_plane(base, base.xZConstructionPlane, y_start, 1)
            sk_hk = base.sketches.add(p_hk)
            add_circle_world(sk_hk, -57.5, y_start, z0 + H, 3.5)
            add_rect_world(sk_hk, -56.0, y_start, z0 + H - 3.0, 3.5, 6.0, 'x', 'z')
            d_y = world_extrude_dist(p_hk, 1, +6.0)
            for i in range(sk_hk.profiles.count):
                extrude_prof(base, sk_hk.profiles.item(i), d_y, JOIN, b_base)

        p_ym17 = offset_plane(base, base.xZConstructionPlane, -17.0, 1)
        sk_hpin = base.sketches.add(p_ym17)
        add_circle_world(sk_hpin, -57.5, -17.0, z0 + H, 1.1)
        extrude_prof(base, sk_hpin.profiles.item(0), world_extrude_dist(p_ym17, 1, +34.0), CUT, b_base)

        # Internal Partitions (1.5mm thick, 11mm high)
        sk_int = base.sketches.add(p_z3)
        add_rect(sk_int, -18.05, -19.0, 1.5, 33.0)
        add_rect(sk_int, -18.05, 19.0, 1.5, 33.0)
        add_rect(sk_int, -1.0, 6.0, 32.0, 1.5)
        add_rect(sk_int, 35.0, 6.0, 30.0, 1.5)
        for i in range(sk_int.profiles.count):
            extrude_prof(base, sk_int.profiles.item(i), 11.0, JOIN, b_base)

        # SG90 Horizontal Screw Bosses & 8.5mm Riser Cradle (body at Z=11.5..23.7, spline at X=-41.5, Z=17.6)
        sk_srv = base.sketches.add(p_z3)
        for sy in (-17.0, 17.0):
            add_rect(sk_srv, -36.0, sy - 11.75, 22.8, 1.5)
            add_rect(sk_srv, -36.0, sy + 11.75, 22.8, 1.5)
            add_rect(sk_srv, -36.0, sy, 18.0, 10.0)
        for i in range(sk_srv.profiles.count):
            extrude_prof(base, sk_srv.profiles.item(i), 8.5, JOIN, b_base)

        sk_boss = base.sketches.add(p_z3)
        for sy in (-17.0, 17.0):
            add_rect(sk_boss, -50.2, sy, 4.2, 10.0)
            add_rect(sk_boss, -21.8, sy, 4.2, 10.0)
        for i in range(sk_boss.profiles.count):
            extrude_prof(base, sk_boss.profiles.item(i), 11.5, JOIN, b_base)

        # Partition 3 + 2nd-Tier Tray Support Ledges (Z=3..12.0mm, leaves Z=13.2..24.0 = 10.8mm 2nd tier!)
        sk_p3 = base.sketches.add(p_z3)
        add_rect(sk_p3, 9.25, -24.5, 1.5, 21.0)
        add_rect(sk_p3, 9.25, -3.0, 1.5, 16.0)
        add_rect(sk_p3, 8.25, -34.5, 48.0, 2.0)   # -Y tray ledge
        add_rect(sk_p3, 8.25, 4.25, 48.0, 2.0)    # +Y tray ledge
        for i in range(sk_p3.profiles.count):
            extrude_prof(base, sk_p3.profiles.item(i), 9.0, JOIN, b_base)

        # Wall Cutouts:
        # +X end: ESP32-S3 USB-C port (to Power Bank up sleeve)
        p_plus_x = offset_plane(base, base.yZConstructionPlane, 56.0, 0)
        sk_px = base.sketches.add(p_plus_x)
        add_rect_world(sk_px, 56.0, 19.7, z0 + 8.5, 11.0, 5.0, 'y', 'z')
        extrude_prof(base, sk_px.profiles.item(0), world_extrude_dist(p_plus_x, 0, -5.0), CUT, b_base)

        # +Y side: Talk Push Button (X=-26) + Power Slide Switch (X=-40)
        p_plus_y = offset_plane(base, base.xZConstructionPlane, 39.0, 1)
        sk_py = base.sketches.add(p_plus_y)
        add_circle_world(sk_py, -26.0, 39.0, z0 + 10.0, 2.25)
        add_rect_world(sk_py, -40.0, 39.0, z0 + 10.5, 7.0, 3.5, 'x', 'z')
        d_py = world_extrude_dist(p_plus_y, 1, -5.0)
        for i in range(sk_py.profiles.count):
            extrude_prof(base, sk_py.profiles.item(i), d_py, CUT, b_base)

        # -Y side: Flat Speaker Grille (X=19..31, Z=4..9) + INMP441 Mic port right beside it (X=41.5, Z=10.5)
        p_minus_y = offset_plane(base, base.xZConstructionPlane, -39.0, 1)
        sk_my = base.sketches.add(p_minus_y)
        for gx in (19.0, 23.0, 27.0, 31.0):
            add_rect_world(sk_my, gx, -39.0, z0 + 6.5, 2.0, 5.0, 'x', 'z')
        add_circle_world(sk_my, 41.5, -39.0, z0 + 10.5, 1.75)
        d_my = world_extrude_dist(p_minus_y, 1, +5.0)
        for i in range(sk_my.profiles.count):
            extrude_prof(base, sk_my.profiles.item(i), d_my, CUT, b_base)

        # ============================================================
        # 2. INVERTED-FAN WATCH LID (110 x 76 x 16.2 mm)
        # Fan & internal light-shield sit INSIDE lid (LEDs face DOWN when closed -> AT YOU when flipped 90 deg!)
        # Flip 180 deg upside-down on printer bed for support-free printing!
        # ============================================================
        lid, z0, _ = get_part_target(root, "02_Watch_Lid", 30.0, assembly_ok)
        LID_WALL_H = 14.0
        sk_lw = lid.sketches.add(z_plane(lid, z0))
        add_rounded_rect(sk_lw, 0, 0, L, W, RC)
        add_rounded_rect(sk_lw, 0, 0, L - 2 * WALL, W - 2 * WALL, RC - WALL)
        b_lid = extrude_prof(lid, pick_outer_ring_profile(sk_lw), LID_WALL_H, NEW).bodies.item(0)
        b_lid.name = "02_Watch_Lid"

        # Solid opaque top plate (Z_local=14.0..16.2) with center 20.4mm F130 motor socket
        sk_lt = lid.sketches.add(z_plane(lid, z0 + LID_WALL_H))
        add_rounded_rect(sk_lt, 0, 0, L, W, RC)
        sk_lt.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 10.2 * MM)
        extrude_prof(lid, pick_outer_ring_profile(sk_lt), 2.2, JOIN, b_lid)

        # Internal Motor Collar inside lid (Z_local=6.0..14.0, holds front of F130 motor facing inward)
        sk_cup = lid.sketches.add(z_plane(lid, z0 + 6.0))
        sk_cup.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 12.5 * MM)
        sk_cup.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 10.2 * MM)
        extrude_prof(lid, pick_outer_ring_profile(sk_cup), 8.0, JOIN, b_lid)

        # Internal Circular Light-Shield Shroud inside lid (ID 71mm, OD 75mm, Z_local=1.5..14.0)
        sk_shroud = lid.sketches.add(z_plane(lid, z0 + 1.5))
        sk_shroud.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 37.5 * MM)
        sk_shroud.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 35.5 * MM)
        extrude_prof(lid, pick_outer_ring_profile(sk_shroud), 12.5, JOIN, b_lid)

        # Center Rounded Barrel Hinge Knuckle (X=-57.5, Z_local=0.0, Y=-8.8..+8.8)
        p_lhk = offset_plane(lid, lid.xZConstructionPlane, -8.8, 1)
        sk_lhk = lid.sketches.add(p_lhk)
        add_circle_world(sk_lhk, -57.5, -8.8, z0, 3.5)
        add_rect_world(sk_lhk, -56.0, -8.8, z0 + 3.0, 3.5, 6.0, 'x', 'z')
        d_ly = world_extrude_dist(p_lhk, 1, +17.6)
        for i in range(sk_lhk.profiles.count):
            extrude_prof(lid, sk_lhk.profiles.item(i), d_ly, JOIN, b_lid)

        p_ly = offset_plane(lid, lid.xZConstructionPlane, -10.0, 1)
        sk_lpin = lid.sketches.add(p_ly)
        add_circle_world(sk_lpin, -57.5, -10.0, z0, 1.1)
        extrude_prof(lid, sk_lpin.profiles.item(0), world_extrude_dist(p_ly, 1, +20.0), CUT, b_lid)

        # Dual SG90 Direct Cam-Slot Rails (Y=+/-31.0, X=-53.5..-20.0):
        # The rotating white SG90 horn pin (r=20mm from spline X=-41.5, Z=12.6) slides straight inside this closed slot!
        for y_tab in (-32.5, 29.5):
            p_tab = offset_plane(lid, lid.xZConstructionPlane, y_tab, 1)
            sk_tab = lid.sketches.add(p_tab)
            add_rect_world(sk_tab, -36.75, y_tab, z0 + 5.25, 33.5, 18.5, 'x', 'z')  # Z_local = -4.0 .. +14.5 (1.4mm solid bottom lip!)
            extrude_prof(lid, sk_tab.profiles.item(0), world_extrude_dist(p_tab, 1, +3.0), JOIN, b_lid)

            # Closed-ended sliding slot (30mm long x 3.2mm high, centered at X=-36.75, Z_local=-1.0)
            p_th = offset_plane(lid, lid.xZConstructionPlane, y_tab - 0.5, 1)
            sk_th = lid.sketches.add(p_th)
            add_rect_world(sk_th, -36.75, y_tab - 0.5, z0 - 1.0, 26.8, 3.2, 'x', 'z')
            add_circle_world(sk_th, -50.15, y_tab - 0.5, z0 - 1.0, 1.6)
            add_circle_world(sk_th, -23.35, y_tab - 0.5, z0 - 1.0, 1.6)
            d_slot = world_extrude_dist(p_th, 1, +4.5)
            for i in range(sk_th.profiles.count):
                extrude_prof(lid, sk_th.profiles.item(i), d_slot, CUT, b_lid)

        # ============================================================
        # 3. MOTOR BACK-CAP (seals back of F130 on outside of lid, blocks all light!)
        # ============================================================
        cap, z0, _ = get_part_target(root, "03_Motor_Back_Cap", 50.0, assembly_ok)
        sk_c = cap.sketches.add(z_plane(cap, z0))
        sk_c.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 12.5 * MM)
        sk_c.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 10.2 * MM)
        b_cap = extrude_prof(cap, pick_outer_ring_profile(sk_c), 15.0, NEW).bodies.item(0)
        b_cap.name = "03_Motor_Back_Cap"

        sk_ct = cap.sketches.add(z_plane(cap, z0 + 15.0))
        sk_ct.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 12.5 * MM)
        extrude_prof(cap, sk_ct.profiles.item(0), 2.0, JOIN, b_cap)

        # ============================================================
        # 4. BALANCED POV BLADE (mounts INSIDE lid: LEDs face DOWN/YOU, Wemos on BACK toward lid roof!)
        # ============================================================
        bld, z0, _ = get_part_target(root, "04_POV_Blade", 72.0, assembly_ok)
        p_bld_0 = z_plane(bld, z0)
        sk_b = bld.sketches.add(p_bld_0)
        add_rounded_rect(sk_b, 0, 0, 68.0, 14.0, 6.8)
        sk_b.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 1.0 * MM)
        b_bld = extrude_prof(bld, pick_outer_ring_profile(sk_b), 2.5, NEW).bodies.item(0)
        b_bld.name = "04_POV_Blade"

        # Back-side Wemos S2 Mini + tiny LiPo mounting deck (hidden behind blade toward lid roof!)
        sk_bd = bld.sketches.add(z_plane(bld, z0 + 2.5))
        add_rounded_rect(sk_bd, 0, 0, 30.0, 19.0, 2.0)
        sk_bd.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 1.0 * MM)
        extrude_prof(bld, pick_outer_ring_profile(sk_bd), 1.2, JOIN, b_bld)

        sk_bu = bld.sketches.add(z_plane(bld, z0 + 3.7))
        add_rect(sk_bu, -14.0, 0.0, 2.0, 19.0)
        add_rect(sk_bu, 14.0, 0.0, 2.0, 19.0)
        for i in range(sk_bu.profiles.count):
            extrude_prof(bld, sk_bu.profiles.item(i), 4.0, JOIN, b_bld)

        # ============================================================
        # 5. SECOND-TIER REMOVABLE TRAY (sits on Z=12.0 ledges, leaves 10.8mm headroom above!)
        # ============================================================
        try_c, z0, _ = get_part_target(root, "05_Second_Tier_Tray", 12.0, assembly_ok)
        sk_tr = try_c.sketches.add(z_plane(try_c, z0))
        add_rect(sk_tr, 8.25, -15.0, 49.0, 38.0)
        b_try = extrude_prof(try_c, sk_tr.profiles.item(0), 1.2, NEW).bodies.item(0)
        b_try.name = "05_Second_Tier_Tray"

        ui.messageBox("Bahr_Meter 24mm 2-Tier + Inverted-Fan Design Created!")
    except:
        if ui:
            ui.messageBox("Failed:\n{}".format(traceback.format_exc()))
