"""Maxey-Riley particle kernel for Parcels, driven by SWASH output.

"""
import numpy as np

# ---------------------------------------------------------------- constants
G = 9.81
NU = 1e-6
RHO_F = 1000.0
CM = 0.5
MU = 0.0               # Coulomb friction coefficient (dimensionless); friction acceleration = MU * G
EPS = 1e-6             # surface tolerance [m]

# Debug switches: every term is multiplied by its factor (1 = on, 0 = off, other values scale it).
# Terms of the particle equation:
#   accel          : whole fluid-acceleration term (pressure + added mass) -- overall factor
#   pressure       : pressure-gradient part of it, 1/(mr+CM) * Du/Dt
#   added_mass     : added-mass part of it,       CM/(mr+CM) * Du/Dt
#   drag           : Schiller-Naumann drag, k * (u_fluid - u_particle)
#   drag_nonlinear : the Rep correction (1 + 0.15 Rep^0.687) in the drag; 0 leaves pure Stokes drag
#   buoyancy       : buoyancy / gravity
#   friction       : Coulomb bed friction
TERMS = {"accel": 1.0, "pressure": 1.0, "added_mass": 1.0, "drag": 1.0,
         "drag_nonlinear": 1.0, "buoyancy": 1.0, "friction": 1.0}
# Parts of the fluid material derivative Du/Dt = du/dt + u du/dx + v du/dy + w du/dz:
DTERMS = {"local": 1.0, "adv_x": 1.0, "adv_y": 1.0, "adv_z": 1.0}

# -1 if botlev is positive downward (SWASH depth h), +1 if it is already an elevation
BED_SIGN = -1.0
# True: stage 1 uses fieldset.UVW[particles]; False: uses the particle's own velocity
LEGACY_STAGE1 = False
# True: fluid velocity is extrapolated linearly above the top layer centre (u, v, w grow towards the surface);
# False: plain fieldset.UVW sampling as before (needs layer fractions from configure)
SURFACE_SAMPLING = False

# ------------------------------------------------- state filled by configure()
ETA_X = ETA_Y = ETA_T = ETA_E = None
LAYER_FRAC_1 = LAYER_FRAC_2 = None      # thickness of the top / second layer as a fraction of the water depth
BOT_X = BOT_Y = BOT_E = None
HS = None


# ---------------------------------------------------------------- set-up
def to_centres(n, sign=+1):
    """Shift node positions to cell centres (last step repeated to keep length)."""
    d = np.diff(n)
    d = np.append(d, d[-1])
    return n + sign * 0.5 * d


def draft(rho_p, diaP, rho_f=1000.0):
    """Submerged height h: h^3 - 3 R h^2 + 4 R^3 (rho_p/rho_f) = 0."""
    R = 0.5 * diaP
    q = rho_p / rho_f
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return diaP
    roots = np.roots([1.0, -3.0 * R, 0.0, 4.0 * R**3 * q])
    ok = (np.abs(roots.imag) < 1e-9 * R) & (roots.real >= 0.0) & (roots.real <= 2.0 * R)
    return float(roots.real[ok][0])


def configure(ds_new, density_particle, diameter_particle,
              mu=None, bed_sign=None, legacy_stage1=None):
    """Load SWASH fields into module state. Call once before building the kernel.

    ds_new : xarray.Dataset with lon, lat, time, watlev (nt, ny, nx), botlev (ny, nx)
    mu     : Coulomb friction coefficient (dimensionless); keeps module default (0.0) if None
    """
    global ETA_X, ETA_Y, ETA_T, ETA_E, BOT_X, BOT_Y, BOT_E, HS, LAYER_FRAC_1, LAYER_FRAC_2
    global BED_SIGN, LEGACY_STAGE1, MU

    if mu is not None:
        MU = float(mu)
    if bed_sign is not None:
        BED_SIGN = float(bed_sign)
    if legacy_stage1 is not None:
        LEGACY_STAGE1 = bool(legacy_stage1)

    lon = ds_new["lon"].values.astype(float)     # node positions
    lat = ds_new["lat"].values.astype(float)

    ETA_X = to_centres(lon[0, :])                # x of the watlev cells
    ETA_Y = to_centres(lat[:, 0])                # y of the watlev cells
    ETA_E = ds_new["watlev"].values.astype(np.float32)       # (nt, ny, nx)
    ETA_E = np.where(ETA_E < -100, np.nan, ETA_E)            # exception values -> NaN
    t = ds_new["time"].values
    ETA_T = ((t - t[0]) / np.timedelta64(1, "s")).astype(float)

    BOT_E = ds_new["botlev"].values.astype(np.float32)       # (ny, nx), fixed in time
    BOT_X, BOT_Y = ETA_X, ETA_Y

    assert BOT_E.shape == (len(BOT_Y), len(BOT_X)), BOT_E.shape
    assert ETA_E.shape == (len(ETA_T), len(ETA_Y), len(ETA_X)), ETA_E.shape

    HS = draft(density_particle, diameter_particle, RHO_F)

    # layer thickness fractions from the deepest wet column at t = 0 (layers keep their fractions as the surface moves)
    d = ds_new["depth"][0].values.astype(float)               # (nz+1, ny, nx) interface heights
    H = np.nanmax(d, axis=0) - np.nanmin(d, axis=0)
    jj, ii = np.unravel_index(np.nanargmax(np.where(np.isfinite(H), H, -np.inf)), H.shape)
    col = np.sort(d[:, jj, ii])                                # bottom -> top
    frac = np.diff(col) / (col[-1] - col[0])
    LAYER_FRAC_1 = float(frac[-1])
    LAYER_FRAC_2 = float(frac[-2]) if len(frac) > 1 else LAYER_FRAC_1
    print("layer thickness fractions (bottom -> top):", np.round(frac, 4))
    return HS


# ---------------------------------------------------------------- helpers
def bed_at(x, y):
    """Bed elevation (positive up) at x, y."""
    X, Y, E = BOT_X, BOT_Y, BOT_E
    x = np.clip(x, X[0], X[-1]); y = np.clip(y, Y[0], Y[-1])
    j = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2)
    k = np.clip(np.searchsorted(Y, y) - 1, 0, len(Y) - 2)
    b = (x - X[j]) / (X[j + 1] - X[j])
    c = (y - Y[k]) / (Y[k + 1] - Y[k])
    h = ((1 - c) * (1 - b) * E[k, j] + (1 - c) * b * E[k, j + 1]
         + c * (1 - b) * E[k + 1, j] + c * b * E[k + 1, j + 1])
    return BED_SIGN * h


def eta_at(fieldset, t, x, y):
    """Free-surface elevation, trilinear in (t, y, x)."""
    T, X, Y, E = ETA_T, ETA_X, ETA_Y, ETA_E
    t = np.clip(t, T[0], T[-1])
    x = np.clip(x, X[0], X[-1])
    y = np.clip(y, Y[0], Y[-1])

    i = np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2)
    j = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2)
    k = np.clip(np.searchsorted(Y, y) - 1, 0, len(Y) - 2)

    a = (t - T[i]) / (T[i + 1] - T[i])
    b = (x - X[j]) / (X[j + 1] - X[j])
    c = (y - Y[k]) / (Y[k + 1] - Y[k])

    def bilin(n):
        return ((1 - c) * (1 - b) * E[n, k, j] + (1 - c) * b * E[n, k, j + 1]
                + c * (1 - b) * E[n, k + 1, j] + c * b * E[n, k + 1, j + 1])

    return (1 - a) * bilin(i) + a * bilin(i + 1)


def sample_uvw(fieldset, t, z, y, x, particles, extrapolate=None):
    """Fluid velocity (u, v, w) at height z.

    extrapolate=True (default: SURFACE_SAMPLING): above the top layer centre the profile is continued
    linearly with the slope between the top two layer centres, so u, v, w keep growing to the surface.
    Layer centres come from the layer thickness fractions found in configure(), so unequal layers work.
    extrapolate=False: plain fieldset.UVW sampling.
    """
    if extrapolate is None:
        extrapolate = SURFACE_SAMPLING
    if not extrapolate:
        return fieldset.UVW[t, z, y, x, particles]

    bed = bed_at(x, y)
    top = np.fmax(eta_at(fieldset, t, x, y), bed)
    H = top - bed
    zc = np.fmin(np.fmax(z, bed), top)

    z1 = top - 0.5 * LAYER_FRAC_1 * H                          # top layer centre
    z2 = top - (LAYER_FRAC_1 + 0.5 * LAYER_FRAC_2) * H         # second layer centre
    f1 = fieldset.UVW[t, z1, y, x, particles]
    f2 = fieldset.UVW[t, z2, y, x, particles]
    f = fieldset.UVW[t, np.fmin(zc, z1), y, x, particles]      # normal sample, never above z1

    above = np.fmax(zc - z1, 0.0)                              # distance above the top centre (0 below it)
    gap = z1 - z2
    scale = np.where(gap > 1e-6, above / np.maximum(gap, 1e-6), 0.0)   # no slope in (almost) dry cells
    return tuple(f[i] + (f1[i] - f2[i]) * scale for i in range(3))


def fluid_state(fieldset, t0, dt, t, z, y, x, particles):
    DX, DY = fieldset.dx, fieldset.dy

    bed = bed_at(x, y)
    top = np.fmax(eta_at(fieldset, t, x, y), bed)    # surface, never below the bed, NaN-safe
    z = np.minimum(np.maximum(z, bed), top)          # keep the stage position inside [bed, top]
    DZ = fieldset.dz[t, z, y, x, particles]          # local layer thickness, after the clamp
    zp = np.minimum(z + DZ, top)
    zm = np.maximum(z - DZ, bed)
    dzs = np.maximum(zp - zm, 1e-6)

    xp = np.minimum(x + DX, ETA_X[-1]); xm = np.maximum(x - DX, ETA_X[0])
    yp = np.minimum(y + DY, ETA_Y[-1]); ym = np.maximum(y - DY, ETA_Y[0])
    dxs = np.maximum(xp - xm, 1e-6)
    dys = np.maximum(yp - ym, 1e-6)

    f = sample_uvw(fieldset, t, z, y, x, particles)
    ft1 = sample_uvw(fieldset, t0 + dt, z, y, x, particles)   # keep t0 + dt inside the time range
    ft0 = sample_uvw(fieldset, t0, z, y, x, particles)
    fxp, fxm = sample_uvw(fieldset, t, z, y, xp, particles), sample_uvw(fieldset, t, z, y, xm, particles)
    fyp, fym = sample_uvw(fieldset, t, z, yp, x, particles), sample_uvw(fieldset, t, z, ym, x, particles)
    fzp, fzm = sample_uvw(fieldset, t, zp, y, x, particles), sample_uvw(fieldset, t, zm, y, x, particles)

    uf, vf, wf = f
    D = tuple(
        DTERMS["local"] * (ft1[i] - ft0[i]) / dt
        + DTERMS["adv_x"] * uf * (fxp[i] - fxm[i]) / dxs
        + DTERMS["adv_y"] * vf * (fyp[i] - fym[i]) / dys
        + DTERMS["adv_z"] * wf * (fzp[i] - fzm[i]) / dzs
        for i in range(3)
    )
    return f, D


def rhs_DiBene(fieldset, t0, dt, t, z, y, x, vp, particles):
    (uf, vf, wf), (Du, Dv, Dw) = fluid_state(fieldset, t0, dt, t, z, y, x, particles)
    up, vp_, wp = vp
    du, dv, dw = uf - up, vf - vp_, wf - wp

    Rep = np.sqrt(du**2 + dv**2 + dw**2) * particles.diaP / NU
    bed = bed_at(x, y)
    eta = np.fmax(eta_at(fieldset, t, x, y), bed)
    mass_ratio = np.where(z < eta - EPS, particles.rho / RHO_F, 1.0)   # tolerance avoids flicker at the surface
    denom = mass_ratio + CM

    # Schiller-Naumann: CD*Rep = 24*(1 + 0.15 Rep^0.687)
    k = 18.0 * NU / particles.diaP**2 * (1.0 + TERMS["drag_nonlinear"] * 0.15 * Rep**0.687) / denom
    am = (TERMS["pressure"] + TERMS["added_mass"] * CM) / denom    # = (1 + CM)/denom with both on
    buoy = (mass_ratio - 1.0) / denom * G

    # bed friction (horizontal only)
    depth = eta - bed
    contact = (z - bed) <= 0.05 * particles.diaP   # tolerance for "touching the bed"
    grounded = contact | (depth <= HS)

    speed = np.sqrt(up**2 + vp_**2 + 1e-12)
    fmag = np.minimum(MU * G, speed / dt)          # friction can at most stop the particle in one step
    fx = np.where(grounded, -fmag * up / speed, 0.0)
    fy = np.where(grounded, -fmag * vp_ / speed, 0.0)

    a, d, b, f = TERMS["accel"], TERMS["drag"], TERMS["buoyancy"], TERMS["friction"]
    return (
        a * am * Du + d * k * du + f * fx,
        a * am * Dv + d * k * dv + f * fy,
        a * am * Dw + d * k * dw - b * buoy,
    )


# ---------------------------------------------------------------- kernel
def DiBeneAdvectionRK4_3D(particles, fieldset):
    dt = particles.dt
    t0, x0, y0, z0 = particles.t, particles.x, particles.y, particles.z
    v0 = (particles.up, particles.vp, particles.wp)

    kx, kv = [], []
    x, y, z, t = x0, y0, z0, t0
    v = tuple(fieldset.UVW[particles]) if LEGACY_STAGE1 else v0
    for c in (0.0, 0.5, 0.5, 1.0):
        if kx:
            x = x0 + c * dt * kx[-1][0]
            y = y0 + c * dt * kx[-1][1]
            z = z0 + c * dt * kx[-1][2]
            v = tuple(v0[i] + c * dt * kv[-1][i] for i in range(3))
            t = t0 + c * dt
        kx.append(v)
        kv.append(rhs_DiBene(fieldset, t0, dt, t, z, y, x, v, particles))

    w = (1, 2, 2, 1)
    dvel = [sum(wi * k[i] for wi, k in zip(w, kv, strict=True)) * dt / 6.0 for i in range(3)]
    dpos = [sum(wi * k[i] for wi, k in zip(w, kx, strict=True)) * dt / 6.0 for i in range(3)]

    # surface and bed handling (no teleport)
    xn, yn, zn = x0 + dpos[0], y0 + dpos[1], z0 + dpos[2]
    bed1 = bed_at(xn, yn)
    eta1 = np.fmax(eta_at(fieldset, t0 + dt, xn, yn), bed1)

    # particles flagged surf > 0.5 are held on the free surface; surf = 0 keeps the old behaviour
    at_surface = (zn >= eta1) | (particles.surf > 0.5)
    on_bed = zn <= bed1                            # checked last, so it wins in dry cells

    dz_step = np.where(on_bed, bed1 - z0,
                       np.where(at_surface, eta1 - z0, dpos[2]))

    wp_new = particles.wp + dvel[2]
    wp_new = np.where(at_surface, 0.0, wp_new)                    # stop at the surface
    wp_new = np.where(on_bed, np.maximum(wp_new, 0.0), wp_new)    # bed blocks downward motion only

    particles.dz += dz_step
    particles.wp = wp_new

    particles.up += dvel[0]
    particles.vp += dvel[1]
    particles.dx += dpos[0]
    particles.dy += dpos[1]
