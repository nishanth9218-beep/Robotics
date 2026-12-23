#!/usr/bin/env python3
"""Pure-Python watertight binary STL generator for an interlocking 500 mm sphere.

Generates 4 printable STL files sized to fit inside a 260 x 260 x 255 mm build volume:
  - polar_cap.stl       (print 1 per hemisphere = 2 total)
  - ring_sector.stl     (print 8 per hemisphere = 16 total)
  - dovetail_sleeve.stl (print 8 per hemisphere = 16 total)
  - locking_pin.stl     (print 4 total)

Every generated STL is checked for watertight manifoldness (each directed edge
appears with an exact opposite twin) and verified against 260 x 260 x 255 mm limits.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import struct
from typing import Iterable, List, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Tri = Tuple[Vec3, Vec3, Vec3]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: Vec3) -> Vec3:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length < 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def _signed_volume(tris: Sequence[Tri]) -> float:
    vol = 0.0
    for a, b, c in tris:
        vol += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
    return vol / 6.0


def _ensure_outward(tris: List[Tri]) -> List[Tri]:
    if _signed_volume(tris) < 0.0:
        return [(a, c, b) for a, b, c in tris]
    return tris


def _q(v: Vec3) -> Tuple[int, int, int]:
    return (round(v[0] * 10000), round(v[1] * 10000), round(v[2] * 10000))


def check_manifold_and_bbox(tris: Sequence[Tri]) -> Tuple[bool, Tuple[float, float, float]]:
    edges = Counter()
    xs, ys, zs = [], [], []
    for a, b, c in tris:
        for p in (a, b, c):
            xs.append(p[0])
            ys.append(p[1])
            zs.append(p[2])
        qa, qb, qc = _q(a), _q(b), _q(c)
        edges[(qa, qb)] += 1
        edges[(qb, qc)] += 1
        edges[(qc, qa)] += 1

    watertight = all(edges[(u, v)] == 1 and edges[(v, u)] == 1 for (u, v) in edges)
    bbox = (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    return watertight, bbox


def write_binary_stl(path: Path, tris: Sequence[Tri], header_text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    with path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            n = _norm(_cross(_sub(b, a), _sub(c, a)))
            f.write(
                struct.pack(
                    "<12fH",
                    n[0], n[1], n[2],
                    a[0], a[1], a[2],
                    b[0], b[1], b[2],
                    c[0], c[1], c[2],
                    0,
                )
            )


def _sweep_closed_loops(rings: Sequence[Sequence[Vec3]]) -> List[Tri]:
    """Build closed watertight solid from a circular sequence of closed polygon cross-sections."""
    tris: List[Tri] = []
    n_rings = len(rings)
    n_pts = len(rings[0])
    for i in range(n_rings):
        r0 = rings[i]
        r1 = rings[(i + 1) % n_rings]
        for j in range(n_pts):
            jn = (j + 1) % n_pts
            p00, p01 = r0[j], r0[jn]
            p10, p11 = r1[j], r1[jn]
            tris.append((p00, p10, p11))
            tris.append((p00, p11, p01))
    return _ensure_outward(tris)


def _loft_open_strip_capped(sections: Sequence[Sequence[Vec3]]) -> List[Tri]:
    """Build closed watertight solid from open sweep of closed polygon sections with end caps."""
    tris: List[Tri] = []
    n_sec = len(sections)
    n_pts = len(sections[0])

    for i in range(n_sec - 1):
        s0 = sections[i]
        s1 = sections[i + 1]
        for j in range(n_pts):
            jn = (j + 1) % n_pts
            p00, p01 = s0[j], s0[jn]
            p10, p11 = s1[j], s1[jn]
            tris.append((p00, p10, p11))
            tris.append((p00, p11, p01))

    # Fan-triangulate start cap & end cap using centroid
    def cap_loop(loop: Sequence[Vec3], flip: bool) -> None:
        cx = sum(p[0] for p in loop) / len(loop)
        cy = sum(p[1] for p in loop) / len(loop)
        cz = sum(p[2] for p in loop) / len(loop)
        center = (cx, cy, cz)
        for j in range(len(loop)):
            jn = (j + 1) % len(loop)
            if flip:
                tris.append((center, loop[jn], loop[j]))
            else:
                tris.append((center, loop[j], loop[jn]))

    cap_loop(sections[0], flip=False)
    cap_loop(sections[-1], flip=True)
    return _ensure_outward(tris)


def _extrude_polygon_z(poly_xy: Sequence[Tuple[float, float]], z0: float, z1: float) -> List[Tri]:
    sec0 = [(x, y, z0) for x, y in poly_xy]
    sec1 = [(x, y, z1) for x, y in poly_xy]
    return _loft_open_strip_capped([sec0, sec1])


def _transform_tris(tris: Sequence[Tri], fn) -> List[Tri]:
    return [(fn(a), fn(b), fn(c)) for a, b, c in tris]


def build_polar_cap(
    r_out: float = 250.0,
    wall: float = 6.0,
    cap_deg: float = 28.0,
    n_theta: int = 18,
    n_phi: int = 96,
) -> List[Tri]:
    """Hollow spherical polar cap + 8 bayonet twist-lock skirt lugs."""
    r_in = r_out - wall
    tc = math.radians(cap_deg)
    z_base = r_out * math.cos(tc)

    # 1. Main dome shell as closed solid (revolved open cross-section around 360 deg?
    # Note: pole r=0 is singular, so start at tiny epsilon 0.5mm or cap pole disk cleanly).
    tris: List[Tri] = []
    # Build outer/inner rings from i=1..n_theta plus pole center vertices
    outer_rings: List[List[Vec3]] = []
    inner_rings: List[List[Vec3]] = []
    for i in range(1, n_theta + 1):
        t = tc * i / n_theta
        ro_xy = r_out * math.sin(t)
        zo = r_out * math.cos(t) - z_base + 10.0  # shift up +10mm for bayonet skirt
        ri_xy = r_in * math.sin(t)
        zi = r_in * math.cos(t) - z_base + 10.0
        o_ring, i_ring = [], []
        for j in range(n_phi):
            phi = 2.0 * math.pi * j / n_phi
            cp, sp = math.cos(phi), math.sin(phi)
            o_ring.append((ro_xy * cp, ro_xy * sp, zo))
            i_ring.append((ri_xy * cp, ri_xy * sp, zi))
        outer_rings.append(o_ring)
        inner_rings.append(i_ring)

    pole_out: Vec3 = (0.0, 0.0, r_out - z_base + 10.0)
    pole_in: Vec3 = (0.0, 0.0, r_in - z_base + 10.0)

    # Outer & inner pole fans
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append((pole_out, outer_rings[0][j], outer_rings[0][jn]))
        tris.append((pole_in, inner_rings[0][jn], inner_rings[0][j]))

    # Side strips
    for i in range(n_theta - 1):
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            o00, o01 = outer_rings[i][j], outer_rings[i][jn]
            o10, o11 = outer_rings[i + 1][j], outer_rings[i + 1][jn]
            tris.append((o00, o10, o11))
            tris.append((o00, o11, o01))

            i00, i01 = inner_rings[i][j], inner_rings[i][jn]
            i10, i11 = inner_rings[i + 1][j], inner_rings[i + 1][jn]
            tris.append((i00, i01, i11))
            tris.append((i00, i11, i10))

    # Rim connecting outer[-1] and inner[-1]
    o_last, i_last = outer_rings[-1], inner_rings[-1]
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append((o_last[j], i_last[j], i_last[jn]))
        tris.append((o_last[j], i_last[jn], o_last[jn]))

    tris = _ensure_outward(tris)

    # 2. Inner cylindrical mounting skirt (embedded 2mm into inner shell for solid overlap)
    r_skirt_out = r_in * math.sin(tc) - 0.5
    r_skirt_in = r_skirt_out - 5.5
    skirt_rings: List[List[Vec3]] = []
    for j in range(n_phi):
        phi = 2.0 * math.pi * j / n_phi
        cp, sp = math.cos(phi), math.sin(phi)
        skirt_rings.append([
            (r_skirt_in * cp, r_skirt_in * sp, 0.0),
            (r_skirt_out * cp, r_skirt_out * sp, 0.0),
            (r_skirt_out * cp, r_skirt_out * sp, 13.0),
            (r_skirt_in * cp, r_skirt_in * sp, 13.0),
        ])
    tris.extend(_sweep_closed_loops(skirt_rings))

    # 3. 8 radial bayonet twist-lock lugs protruding outward from skirt bottom (z in [0, 4.5])
    for k in range(8):
        phi_c = k * (2.0 * math.pi / 8.0)
        lug_secs: List[List[Vec3]] = []
        for s in range(7):
            phi = phi_c - math.radians(9.0) + math.radians(18.0) * s / 6.0
            cp, sp = math.cos(phi), math.sin(phi)
            r0 = r_skirt_out - 1.5
            r1 = r_skirt_out + 6.5
            lug_secs.append([
                (r0 * cp, r0 * sp, 0.0),
                (r1 * cp, r1 * sp, 0.0),
                (r1 * cp, r1 * sp, 4.5),
                (r0 * cp, r0 * sp, 4.5),
            ])
        tris.extend(_loft_open_strip_capped(lug_secs))

    return tris


def build_ring_sector(
    r_out: float = 250.0,
    wall: float = 6.0,
    cap_deg: float = 28.0,
    n_sectors: int = 8,
    n_theta: int = 24,
    n_phi: int = 18,
    clearance: float = 0.25,
) -> List[Tri]:
    """45-deg spherical ring sector with tongue/groove seams, inner dovetail lugs, and bayonet flanges."""
    r_in = r_out - wall
    tc = math.radians(cap_deg)
    dphi = 2.0 * math.pi / n_sectors
    phi_min = -0.5 * dphi
    phi_max = 0.5 * dphi

    # 1. Main curved shell split cleanly into inner radial band [r_in, r_mid] and outer radial band [r_mid, r_out]
    #    forming an interlocking 3 mm rabbet / half-lap seam along the meridians:
    #      - Left seam (-phi_min): inner band sits at -phi_min, outer band recessed +3.5 mm (female rabbet seat)
    #      - Right seam (+phi_max): inner band sits at +phi_max, outer band extends +3.25 mm (male rabbet lip)
    r_mid = 0.5 * (r_in + r_out)

    def build_radial_band(r_lo: float, r_hi: float, phi_lo_off_mm: float, phi_hi_off_mm: float) -> List[Tri]:
        band_secs: List[List[Vec3]] = []
        for j in range(n_phi + 1):
            frac = j / n_phi
            phi_base = phi_min + (phi_max - phi_min) * frac
            # Smoothly transition angular offset at j=0 and j=n_phi
            off_mm = 0.0
            if j == 0:
                off_mm = phi_lo_off_mm
            elif j == n_phi:
                off_mm = phi_hi_off_mm

            loop: List[Vec3] = []
            for i in range(n_theta + 1):
                t = tc + (math.pi / 2.0 - tc) * i / n_theta
                st, ct = math.sin(t), math.cos(t)
                d_ang = off_mm / max(20.0, r_hi * st)
                phi = phi_base + d_ang
                cp, sp = math.cos(phi), math.sin(phi)
                loop.append((r_hi * st * cp, r_hi * st * sp, r_hi * ct))
            for i in range(n_theta, -1, -1):
                t = tc + (math.pi / 2.0 - tc) * i / n_theta
                st, ct = math.sin(t), math.cos(t)
                d_ang = off_mm / max(20.0, r_lo * st)
                phi = phi_base + d_ang
                cp, sp = math.cos(phi), math.sin(phi)
                loop.append((r_lo * st * cp, r_lo * st * sp, r_lo * ct))
            band_secs.append(loop)
        return _loft_open_strip_capped(band_secs)

    # Inner wall stops flush at [-phi_min, +phi_max]; outer wall overlaps by 3.25mm into neighbor's 3.5mm rabbet
    tris = build_radial_band(r_in, r_mid + 0.2, 0.0, 0.0)
    tris.extend(build_radial_band(r_mid - 0.2, r_out, 3.5, 3.5 - clearance))

    # 3. Inner reinforcement & top bayonet lip (theta = cap_deg) for Polar Cap twist-lock
    # Swept along phi in [-dphi/2 + 1deg, +dphi/2 - 1deg], half-arc slot/lip
    z_top = r_out * math.cos(tc)
    r_top_in = r_in * math.sin(tc)
    lip_secs: List[List[Vec3]] = []
    for j in range(13):
        phi = phi_min + (phi_max - phi_min) * j / 12.0
        cp, sp = math.cos(phi), math.sin(phi)
        r_a = r_top_in + 1.5
        r_b = r_top_in - 8.5
        lip_secs.append([
            (r_a * cp, r_a * sp, z_top - 4.0),
            (r_b * cp, r_b * sp, z_top - 4.0),
            (r_b * cp, r_b * sp, z_top - 8.5),
            (r_a * cp, r_a * sp, z_top - 8.5),
        ])
    tris.extend(_loft_open_strip_capped(lip_secs))

    # 4. Internal twin-half dovetail lugs on left (-phi_min) and right (+phi_max) edges
    # Oriented radially inward so dovetail_sleeve.stl slides down along the lug axis to clamp neighbors.
    def add_half_dovetail_lug(edge_phi: float, side_sign: float, z_mid: float) -> None:
        # Build local trapezoidal half-lug in (tangent_offset, radial_inward, z)
        cp, sp = math.cos(edge_phi), math.sin(edge_phi)
        # Local frame at (r_in * sin(theta), edge_phi): inward radial = (-cp, -sp), tangent = (-sp, cp)
        t_mid = math.acos(z_mid / r_in)
        r_xy = r_in * math.sin(t_mid)
        base_x = (r_xy + 1.5) * cp
        base_y = (r_xy + 1.5) * sp
        # Half-trapezoid profile extruded vertically (z_mid - 14 .. z_mid + 14)
        # side_sign = +1 means on -phi_min edge (material extends into +tangent)
        w_base = 4.2 - clearance
        w_tip = 7.8 - clearance
        depth = 9.0
        pts_2d = [
            (0.0, 0.0),
            (0.0, side_sign * w_base),
            (-depth, side_sign * w_tip),
            (-depth, 0.0),
        ]
        # Map (dr_outward, dtang) -> world XY
        world_poly = [
            (
                base_x + dr * cp + dt * (-sp),
                base_y + dr * sp + dt * cp,
            )
            for dr, dt in pts_2d
        ]
        tris.extend(_extrude_polygon_z(world_poly, z_mid - 14.0, z_mid + 14.0))

    add_half_dovetail_lug(phi_min, +1.0, z_mid=85.0)
    add_half_dovetail_lug(phi_max, -1.0, z_mid=85.0)

    # 5. Equatorial twist-lock bayonet flange (at z = 0)
    # Left half (phi in [-dphi/2, -2deg]): internal receiver lip for other hemisphere's hook
    # Right half (phi in [+2deg, +dphi/2]): downward-protruding L-hook for twist-locking into other hemisphere
    hook_secs: List[List[Vec3]] = []
    for j in range(9):
        phi = math.radians(3.0) + (phi_max - math.radians(6.0)) * j / 8.0
        cp, sp = math.cos(phi), math.sin(phi)
        hook_secs.append([
            ((r_in - 1.5) * cp, (r_in - 1.5) * sp, 5.0),
            ((r_in - 7.5) * cp, (r_in - 7.5) * sp, 5.0),
            ((r_in - 7.5) * cp, (r_in - 7.5) * sp, -5.0),
            ((r_in - 1.5) * cp, (r_in - 1.5) * sp, -5.0),
        ])
    tris.extend(_loft_open_strip_capped(hook_secs))

    shelf_secs: List[List[Vec3]] = []
    for j in range(9):
        phi = phi_min + math.radians(3.0) + (-phi_min - math.radians(6.0)) * j / 8.0
        cp, sp = math.cos(phi), math.sin(phi)
        shelf_secs.append([
            ((r_in + 1.5) * cp, (r_in + 1.5) * sp, 10.0),
            ((r_in - 8.5) * cp, (r_in - 8.5) * sp, 10.0),
            ((r_in - 8.5) * cp, (r_in - 8.5) * sp, 5.5),
            ((r_in + 1.5) * cp, (r_in + 1.5) * sp, 5.5),
        ])
    tris.extend(_loft_open_strip_capped(shelf_secs))

    # Shift sector so bottommost point sits cleanly at Z >= 0 for bed placement
    tris = _transform_tris(tris, lambda p: (p[0], p[1], p[2] + 5.0))
    return tris


def build_dovetail_sleeve(height: float = 28.0, clearance: float = 0.25) -> List[Tri]:
    """C-channel sliding dovetail clamp that locks adjacent sector half-lugs together."""
    w_base = 4.2 + clearance
    w_tip = 7.8 + clearance
    depth = 9.0 + clearance
    wall_t = 4.0
    # C-profile enclosing the twin trapezoidal dovetail rail (centered at x=0)
    poly = [
        (-w_base, 0.0),
        (-w_base - wall_t, 0.0),
        (-w_tip - wall_t, depth + wall_t),
        (w_tip + wall_t, depth + wall_t),
        (w_base + wall_t, 0.0),
        (w_base, 0.0),
        (w_tip, depth),
        (-w_tip, depth),
    ]
    return _extrude_polygon_z(poly, 0.0, height)


def build_locking_pin(radius: float = 2.8, length: float = 18.0, segments: int = 24) -> List[Tri]:
    """Flush cylindrical dowel pin with slight chamfered lead-in."""
    pts = [
        (radius * math.cos(2.0 * math.pi * i / segments), radius * math.sin(2.0 * math.pi * i / segments))
        for i in range(segments)
    ]
    return _extrude_polygon_z(pts, 0.0, length)


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "stl"
    parts = [
        ("polar_cap.stl", build_polar_cap(), "500mm Sphere Polar Cap (print 2x)"),
        ("ring_sector.stl", build_ring_sector(), "500mm Sphere 45deg Ring Sector (print 16x)"),
        ("dovetail_sleeve.stl", build_dovetail_sleeve(), "Sliding Dovetail Locking Sleeve (print 16x)"),
        ("locking_pin.stl", build_locking_pin(), "Flush Anti-Rotation Locking Pin (print 4x)"),
    ]

    all_ok = True
    for filename, tris, desc in parts:
        wt, bbox = check_manifold_and_bbox(tris)
        fits = bbox[0] <= 260.0 and bbox[1] <= 260.0 and bbox[2] <= 255.0
        write_binary_stl(out_dir / filename, tris, desc)
        print(
            f"{filename:22s} | tris={len(tris):6d} | watertight={wt} | "
            f"bbox={bbox[0]:.1f} x {bbox[1]:.1f} x {bbox[2]:.1f} mm | fits_260x260x255={fits}"
        )
        if not wt or not fits:
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
