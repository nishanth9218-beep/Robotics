// Parametric Interlocking 500 mm Sphere Generator (OpenSCAD)
// Printer Envelope: 260 x 260 x 255 mm
// Usage: Open in OpenSCAD, set `part = "polar_cap" | "ring_sector" | "dovetail_sleeve" | "locking_pin"`, render (F6), export STL.

part = "ring_sector"; // ["polar_cap", "ring_sector", "dovetail_sleeve", "locking_pin"]

outer_diameter = 500;
wall_thickness = 6;
cap_angle_deg  = 28;
sectors        = 8;
clearance      = 0.25;

R_out = outer_diameter / 2;
R_in  = R_out - wall_thickness;
dphi  = 360 / sectors;
z_cap = R_out * cos(cap_angle_deg);

module spherical_wedge(phi0, phi1, theta0, theta1) {
    intersection() {
        difference() {
            sphere(r = R_out, $fn = 128);
            sphere(r = R_in, $fn = 128);
        }
        // Angular phi sector
        rotate([0, 0, phi0])
            linear_extrude(height = R_out * 2.2, center = true)
                polygon([[0, 0], [R_out * 1.5, 0], [R_out * 1.5 * cos(phi1 - phi0), R_out * 1.5 * sin(phi1 - phi0)]]);
        // Z-band matching theta0..theta1
        translate([0, 0, R_out * cos(theta1)])
            cylinder(r = R_out * 1.1, h = R_out * (cos(theta0) - cos(theta1)));
    }
}

module polar_cap() {
    r_skirt = R_in * sin(cap_angle_deg) - 0.5;
    translate([0, 0, -z_cap + 10]) union() {
        difference() {
            sphere(r = R_out, $fn = 128);
            sphere(r = R_in, $fn = 128);
            translate([0, 0, -R_out]) cylinder(r = R_out * 1.1, h = R_out + z_cap);
        }
        // Bayonet collar
        translate([0, 0, z_cap - 10]) difference() {
            cylinder(r = r_skirt, h = 13, $fn = 128);
            translate([0, 0, -0.1]) cylinder(r = r_skirt - 5.5, h = 13.2, $fn = 128);
        }
        // 8 bayonet twist-lock lugs
        for (k = [0 : sectors - 1]) {
            rotate([0, 0, k * dphi]) translate([r_skirt - 1.5, -12, z_cap - 10])
                cube([8, 24, 4.5]);
        }
    }
}

module ring_sector() {
    translate([0, 0, 5]) union() {
        spherical_wedge(-dphi/2, dphi/2, cap_angle_deg, 90);
        // Equatorial twist-lock hook (+phi half)
        rotate_extrude(angle = dphi/2 - 3, $fn = 64)
            translate([R_in - 7.5, -5, 0]) square([6.0, 10.0]);
        // Equatorial receiver shelf (-phi half)
        rotate([0, 0, -dphi/2 + 3]) rotate_extrude(angle = dphi/2 - 6, $fn = 64)
            translate([R_in - 8.5, 5.5, 0]) square([10.0, 4.5]);
    }
}

module dovetail_sleeve() {
    w_b = 4.2 + clearance;
    w_t = 7.8 + clearance;
    d = 9.0 + clearance;
    t = 4.0;
    linear_extrude(height = 28)
        polygon([[-w_b, 0], [-w_b - t, 0], [-w_t - t, d + t], [w_t + t, d + t],
                 [w_b + t, 0], [w_b, 0], [w_t, d], [-w_t, d]]);
}

module locking_pin() {
    cylinder(r = 2.8, h = 18, $fn = 32);
}

if (part == "polar_cap") polar_cap();
else if (part == "ring_sector") ring_sector();
else if (part == "dovetail_sleeve") dovetail_sleeve();
else if (part == "locking_pin") locking_pin();
