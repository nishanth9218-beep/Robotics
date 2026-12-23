# 500 mm Interlocking 3D-Printed Sphere (`260 × 260 × 255 mm` Build Volume)

Parametric CAD & watertight STL kit for a **500 mm outer diameter hollow sphere** (`6 mm` wall thickness, `488 mm` inner diameter) split so every component fits comfortably inside a **`260 × 260 × 255 mm`** printer envelope and interlocks mechanically without glue or metal screws.

## Bill of Printable Parts

| STL File | Qty (1 Hemisphere) | Qty (Full Sphere) | Measured Bounding Box (mm) | Fits `260×260×255`? | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| [polar_cap.stl](stl/polar_cap.stl) | **1** | **2** | `241.1 × 241.1 × 39.3` | Yes | Top dome (`0°–28°`) with 8 bayonet twist-lock lugs |
| [ring_sector.stl](stl/ring_sector.stl) | **8** | **16** | `152.0 × 193.3 × 225.7` | Yes | 45° sector (`28°–90°`) with 3 mm rabbet seam, twin dovetail half-lugs, cap bayonet lip & equatorial twist-lock flange |
| [dovetail_sleeve.stl](stl/dovetail_sleeve.stl) | **8** | **16** | `24.1 × 13.2 × 28.0` | Yes | Sliding C-channel dovetail clamp locking adjacent sectors together |
| [locking_pin.stl](stl/locking_pin.stl) | **2** | **4** | `5.6 × 5.6 × 18.0` | Yes | Optional anti-rotation pin (2 cap locks, 2 equator locks) |

- **Main shell parts**: **9 per hemisphere** (`18` total for the full sphere)
- **Locking clips/pins**: `8` dovetail sleeves per hemisphere (`16` total) + `4` pins
- **Estimated shell volume**: `~2,300 cm³` per hemisphere (`~4,600 cm³` total; ~2.8–3.5 kg PETG/PLA at 25% gyroid infill)

## Recommended Print Settings
- **Material**: PETG or PLA+ (PETG recommended for slight flex on bayonet/dovetail snaps)
- **Clearance**: `0.25 mm` built into dovetails and rabbet seams
- **Walls / Infill**: 3–4 perimeters, `20–25%` gyroid infill, `0.20 mm` layer height
- **Orientation**:
  - `ring_sector.stl`: Print **upright** (equatorial rim on bed + `5 mm` outer brim; max overhang reaches `62°` only near top rim — enable tree supports touching buildplate under top bayonet lip).
  - `polar_cap.stl`: Print **convex-side UP** with light tree support under the inner pole dome ceiling.
  - `dovetail_sleeve.stl` & `locking_pin.stl`: Print flat/upright with **0 supports** (`100%` infill for maximum shear strength).

## Interlocking Assembly Sequence

1. **Assemble Hemisphere A (9 shell parts + 8 dovetail sleeves)**
   - Seat 8 × `ring_sector.stl` in a circle on a flat table so each sector's `3.25 mm` outer rabbet lip overlaps its neighbor's `3.5 mm` rabbet pocket.
   - From the open interior of the hemisphere, slide 1 × `dovetail_sleeve.stl` down over each of the 8 twin-lug dovetail rails across the seams—clamping all 8 sectors into a rigid ring.
   - Drop 1 × `polar_cap.stl` onto the top opening and **twist 22.5°** so its 8 bayonet lugs lock beneath the sector lips.
2. **Assemble Hemisphere B**
   - Repeat Step 1 with the second identical set of parts.
3. **Assemble the Complete 500 mm Sphere**
   - Invert Hemisphere B onto Hemisphere A rotated by **22.5°**, aligning Hemisphere B's 8 equatorial L-hooks with the open slots on Hemisphere A.
   - Press flat at the equator and **twist Hemisphere B 22.5°** until all 8 equatorial bayonet hooks engage cleanly under the receiver shelves (optionally secure with `locking_pin.stl` or a dab of CA/epoxy if permanent).

## Regenerate / Customize Parameters
Edit `outer_diameter_mm`, `wall_thickness_mm`, or `clearance_mm` in [sphere_params.py](sphere_params.py) / [generate_sphere_stls.py](generate_sphere_stls.py) / [sphere_interlock.scad](sphere_interlock.scad), then run:
```bash
python3 sphere_shell/generate_sphere_stls.py
```
