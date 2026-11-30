"""Small helpers to play with Gaia DR4 epoch astrometry (pre-release now, full DR4 from 2 Dec 2026).

Column names follow the draft Gaia DR4 data model (section 3.1, epoch_astrometry) and the
pre-release file GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml.  The along-scan model is the one
used in ESA's notebooks (esa/gaia-bhthree, esa/gaia-supdate):

    w = (da* + pmra t) sin(psi) + (dd + pmdec t) cos(psi) + plx * f_plx      (5 parameters)
      + (B X + G Y) sin(psi) + (A X + F Y) cos(psi)                           (orbit, Thiele-Innes)

with X = cos E - e, Y = sqrt(1-e^2) sin E.  For fixed (P, e, T0) this is linear in 9 numbers.
"""
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.table import Table
from astropy.time import Time
from scipy.optimize import brentq, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
PRERELEASE_XML = os.path.join(DATA_DIR, 'GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')
PRERELEASE_URL = ('https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/dr4-prerelease/'
                  'gaia-dr4-prerelease-epoch-astrometry_2026-06-26.zip')

# Names of the pre-release sources (DR4 source_ids, from the ESA pre-release page)
PRERELEASE_NAMES = {'HD 114762': 3937211745905473024, 'Gaia-4': 1457486023639239296,
                    'Gaia BH3': 4318465066420528000, 'HD 183633': 4181040337841125632,
                    'LSPM J1324+6124': 1663617687609809280}

# Time zero points, as in gaiasupdate/constants.py
T_OBS_ZERO = Time('2010-01-01T00:00:00', scale='tcb').jyear  # obs_time_tcb counts ns from here
T_REF = 2017.5                                                 # DR4 reference epoch (J2017.5 TCB)
NS_PER_YEAR = 365.25 * 86400e9
DAYS_PER_YEAR = 365.25
MJUP_PER_MSUN = 1047.57


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
def _flt(x):
    return np.ma.filled(np.ma.asarray(x, dtype=float), np.nan)


def tidy_epochs(tab):
    """epoch_astrometry table (one row per transit, arrays per CCD) -> tidy DataFrame, one row per CCD.

    Keeps only CCD observations with used_by_agis_al == True (this drops the SkyMapper CCD and the
    outliers rejected by the DR4 astrometric solution).
    """
    rows = []
    for r in tab:
        used = np.ma.filled(np.ma.asarray(r['used_by_agis_al']), False).astype(bool)
        t_ns = _flt(r['obs_time_tcb']) + float(np.ma.filled(r['obs_time_bary_corr'], np.nan))
        rows.append(pd.DataFrame({
            'source_id': int(r['source_id']),
            'transit_id': int(r['transit_id']),
            't': T_OBS_ZERO + t_ns / NS_PER_YEAR - T_REF,      # years since J2017.5 (barycentric TCB)
            'psi': _flt(r['scan_pos_angle']),                   # scan position angle (deg)
            'w': _flt(r['centroid_pos_al']),                    # along-scan abscissa (mas) w.r.t. ra0/dec0
            'w_err': _flt(r['centroid_pos_error_al']),          # its uncertainty (mas)
            'plx_factor': float(np.ma.filled(r['parallax_factor_al'], np.nan)),
            'used': used,
        }))
    df = pd.concat(rows, ignore_index=True)
    df = df[df['used']].drop(columns='used').dropna().sort_values('t').reset_index(drop=True)
    df.attrs.update(ra0=float(tab['ra0'][0]), dec0=float(tab['dec0'][0]),
                    agis_source_excess_noise=float(tab['agis_source_excess_noise'][0]))
    return df


def _read_prerelease():
    if not os.path.exists(PRERELEASE_XML):
        os.makedirs(DATA_DIR, exist_ok=True)
        zpath = os.path.join(DATA_DIR, 'prerelease.zip')
        urllib.request.urlretrieve(PRERELEASE_URL, zpath)
        zipfile.ZipFile(zpath).extractall(DATA_DIR)
    return Table.read(PRERELEASE_XML, format='votable')


def dr4_id_from_dr3(dr3_id):
    """DR3 source_id -> DR4 source_id via the official gaiadr4.dr3_neighbourhood table.

    CHECK ON RELEASE DAY: table/column names are from the draft DR4 data model (section 7.3).
    """
    from astroquery.gaia import Gaia
    q = f"""SELECT source_id, dr3_source_id, angular_distance, magnitude_difference, probable_match
            FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id = {int(dr3_id)}
            ORDER BY angular_distance"""
    res = Gaia.launch_job(q).get_results().to_pandas()
    good = res[res['probable_match'].astype(bool)]
    if len(good) == 0:
        raise ValueError(f'No probable DR4 match for DR3 {dr3_id}:\n{res}')
    if len(good) > 1:
        print(f'Note: {len(good)} probable DR4 matches for DR3 {dr3_id}, taking the closest:\n{good}')
    return int(good['source_id'].iloc[0])


def dr3_id_from_name(name):
    """Star name -> Gaia DR3 source_id using SIMBAD."""
    from astroquery.simbad import Simbad
    ids = Simbad.query_objectids(name)
    col = [c for c in ids.colnames if c.lower() == 'id'][0]
    for i in ids[col]:
        if str(i).startswith('Gaia DR3 '):
            return int(str(i).split()[-1])
    raise ValueError(f'No Gaia DR3 id found in SIMBAD for {name}')


def load_epochs(star, source='prerelease'):
    """Return a tidy DataFrame of along-scan epoch astrometry for one star.

    star   : name (e.g. 'Gaia-4') or source_id.
             source='prerelease' -> the DR4 source_id as listed on the pre-release page.
             source='dr4'        -> a Gaia DR3 source_id (or a name, resolved via SIMBAD);
                                    it is mapped to DR4 via gaiadr4.dr3_neighbourhood.
    Columns: t (yr since J2017.5), psi (deg), w (mas), w_err (mas), plx_factor.
    """
    if source == 'prerelease':
        sid = PRERELEASE_NAMES.get(star, star)
        tab = _read_prerelease()
        tab = tab[tab['source_id'] == int(sid)]
        if len(tab) == 0:
            raise ValueError(f'{star} is not one of the 12 pre-release sources')
    elif source == 'dr4':
        # ---- CHECK ON RELEASE DAY: release name / DataLink options from the draft data model ----
        from astroquery.gaia import Gaia
        dr3 = dr3_id_from_name(star) if isinstance(star, str) else int(star)
        sid = dr4_id_from_dr3(dr3)
        files = Gaia.load_data(ids=[sid], data_release='Gaia DR4', retrieval_type='EPOCH_ASTROMETRY',
                               data_structure='RAW', format='votable')
        tab = list(files.values())[0][0].to_table()
        tab = tab[tab['source_id'] == sid]
    else:
        raise ValueError("source must be 'prerelease' or 'dr4'")
    return tidy_epochs(tab)


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
def design_5p(df):
    s, c, t = np.sin(np.radians(df['psi'])), np.cos(np.radians(df['psi'])), df['t']
    return np.column_stack([s, c, df['plx_factor'], t * s, t * c])


def kepler_XY(t, P, e, T0):
    """Elliptical rectangular coordinates X, Y.  t, T0 in years; P in days."""
    M = 2 * np.pi * (np.asarray(t) - T0) * DAYS_PER_YEAR / P
    E = M + e * np.sin(M)
    for _ in range(50):  # Newton iterations for Kepler's equation
        dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E = E - dE
        if np.max(np.abs(dE)) < 1e-10:
            break
    return np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)


def design_orbit(df, P, e, T0):
    """Columns multiplying the Thiele-Innes constants, in the order B, G, A, F."""
    X, Y = kepler_XY(df['t'], P, e, T0)
    s, c = np.sin(np.radians(df['psi'])), np.cos(np.radians(df['psi']))
    return np.column_stack([X * s, Y * s, X * c, Y * c])


def wls(M, y, err):
    """Weighted linear least squares. Returns (coefficients, covariance, chi2)."""
    Mw, yw = M / err[:, None], y / err
    coef, *_ = np.linalg.lstsq(Mw, yw, rcond=None)
    return coef, np.linalg.inv(Mw.T @ Mw), np.sum((yw - Mw @ coef) ** 2)


def thiele_innes_to_campbell(A, B, F, G):
    """Thiele-Innes (A, B, F, G) -> a0 (same units), i, Omega, omega (deg). Omega in [0, 180)."""
    p = np.hypot(A + G, B - F)          # a0 (1 + cos i)
    q = np.hypot(A - G, B + F)          # a0 (1 - cos i)
    wpO = np.arctan2(B - F, A + G)      # omega + Omega
    wmO = np.arctan2(-B - F, A - G)     # omega - Omega
    omega, Omega = (wpO + wmO) / 2, (wpO - wmO) / 2
    if Omega < 0:
        Omega, omega = Omega + np.pi, omega + np.pi
    if Omega >= np.pi:
        Omega, omega = Omega - np.pi, omega - np.pi
    a0 = (p + q) / 2
    inc = np.degrees(np.arccos((p - q) / (p + q)))
    return a0, inc, np.degrees(Omega), np.degrees(omega) % 360


def campbell_to_thiele_innes(a0, inc, Omega, omega):
    i, O, w = np.radians([inc, Omega, omega])
    A = a0 * (np.cos(w) * np.cos(O) - np.sin(w) * np.sin(O) * np.cos(i))
    B = a0 * (np.cos(w) * np.sin(O) + np.sin(w) * np.cos(O) * np.cos(i))
    F = -a0 * (np.sin(w) * np.cos(O) + np.cos(w) * np.sin(O) * np.cos(i))
    G = -a0 * (np.sin(w) * np.sin(O) - np.cos(w) * np.cos(O) * np.cos(i))
    return A, B, F, G


def companion_mass(a0_mas, plx_mas, P_days, m1_msun):
    """Companion mass (M_sun) assuming a dark companion (photocentre orbit = orbit of the star)."""
    a1_au = a0_mas / plx_mas
    f = a1_au**3 / (P_days / DAYS_PER_YEAR) ** 2           # = m2^3 / (m1 + m2)^2
    return brentq(lambda m2: m2**3 / (m1_msun + m2) ** 2 - f, 1e-8, 1e4)


def fit_orbit(df, P_min=10, P_max=4000, n_periods=2000,
              e_grid=(0.0, 0.3, 0.6, 0.85), n_T0=6, polish=True):
    """Grid fit of 5 parameters + one Keplerian orbit.

    For each period: try a coarse (e, T0) grid, solve the linear problem, keep the best chi2.
    Then (optionally) polish (P, e, T0) locally with Nelder-Mead from the best grid point.
    Returns a dict with the periodogram, best orbit, Campbell elements, residuals.
    """
    y, err = df['w'].to_numpy(), df['w_err'].to_numpy()
    M5 = design_5p(df)
    coef5, _, chi2_5p = wls(M5, y, err)
    periods = 1 / np.linspace(1 / P_max, 1 / P_min, n_periods)   # uniform in frequency

    def chi2_at(P, e, T0):
        return wls(np.hstack([M5, design_orbit(df, P, e, T0)]), y, err)[2]

    # Same linear fit as chi2_at, but for all (e, T0) trials of one period at once (for speed).
    # We fit the no-planet residuals r: same chi2 as fitting w, since the 5p columns are included.
    rw, M5w = (y - M5 @ coef5) / err, M5 / err[:, None]
    s, c = np.sin(np.radians(df['psi'].to_numpy())), np.cos(np.radians(df['psi'].to_numpy()))
    e_try = np.array([0.0] + [e for e in e_grid if e > 0 for _ in range(n_T0)])
    ph_try = np.array([0.0] + [k / n_T0 for e in e_grid if e > 0 for k in range(n_T0)])

    chi2_grid, best = np.empty(n_periods), (np.inf, None)
    for k, P in enumerate(periods):
        T0_try = ph_try * P / DAYS_PER_YEAR
        X, Y = kepler_XY(df['t'].to_numpy()[None, :], P, e_try[:, None], T0_try[:, None])
        Mw = np.concatenate([np.broadcast_to(M5w, X.shape + (5,)),
                             np.stack([X * s, Y * s, X * c, Y * c], axis=-1) / err[:, None]], axis=-1)
        b = Mw.transpose(0, 2, 1) @ rw
        sol = np.linalg.solve(Mw.transpose(0, 2, 1) @ Mw, b[..., None])[..., 0]
        chi2 = chi2_5p - np.einsum('ki,ki->k', b, sol)
        j = np.argmin(chi2)
        chi2_grid[k] = chi2[j]
        if chi2[j] < best[0]:
            best = (chi2[j], P, e_try[j], T0_try[j])

    _, P, e, T0 = best
    if polish:
        def obj(x):
            P_, e_, T0_ = x
            return chi2_at(P_, e_, T0_) if (0 <= e_ < 0.97 and P_ > 0) else 1e30
        P, e, T0 = minimize(obj, [P, max(e, 0.05), T0], method='Nelder-Mead',
                            options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000)).x

    Mo = design_orbit(df, P, e, T0)
    coef, cov, chi2 = wls(np.hstack([M5, Mo]), y, err)
    Bc, Gc, Ac, Fc = coef[5:]
    a0, inc, Omega, omega = thiele_innes_to_campbell(Ac, Bc, Fc, Gc)
    T0 = T0 % (P / DAYS_PER_YEAR)   # report the periastron time closest after J2017.5
    return dict(
        periods=periods, dchi2=chi2_5p - chi2_grid,
        P=P, e=e, T0_yr=T_REF + T0, A=Ac, B=Bc, F=Fc, G=Gc,
        a0=a0, inc=inc, Omega=Omega, omega=omega,
        ra_off=coef[0], dec_off=coef[1], plx=coef[2], pmra=coef[3], pmdec=coef[4],
        plx_err=np.sqrt(cov[2, 2]),
        chi2_5p=chi2_5p, chi2_orbit=chi2, dchi2_best=chi2_5p - chi2, n_obs=len(df),
        resid_5p=y - M5 @ coef5,                         # residuals of the no-planet model
        orbit_al=Mo @ coef[5:],                          # fitted orbit projected along scan
        resid_orbit=y - np.hstack([M5, Mo]) @ coef,      # residuals of the planet model
    )


def summary(fit, m1_msun=None):
    """One-line-per-quantity summary as a pandas Series."""
    out = {'P (d)': fit['P'], 'e': fit['e'], 'a0 (mas)': fit['a0'], 'i (deg)': fit['inc'],
           'Omega (deg)': fit['Omega'], 'omega (deg)': fit['omega'], 'T_peri (yr)': fit['T0_yr'],
           'parallax (mas)': fit['plx'], 'delta chi2': fit['dchi2_best'], 'N_ccd': fit['n_obs'],
           'chi2/dof (planet)': fit['chi2_orbit'] / (fit['n_obs'] - 12)}
    if m1_msun is not None:
        m2 = companion_mass(fit['a0'], fit['plx'], fit['P'], m1_msun)
        out['M2 (M_jup)'] = m2 * MJUP_PER_MSUN
        out['M2 (M_sun)'] = m2
    return pd.Series(out)


# ----------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------
def plot_fit(df, fit, title=''):
    """Periodogram, along-scan residuals vs time, and the fitted sky-plane orbit."""
    fig = plt.figure(figsize=(13, 7.5))
    ax1 = fig.add_subplot(2, 2, (1, 2))
    ax1.semilogx(fit['periods'], fit['dchi2'], 'k', lw=0.8)
    ax1.axvline(fit['P'], color='C3', ls=':', label=f"best P = {fit['P']:.1f} d")
    ax1.set(xlabel='Period (d)', ylabel=r'$\Delta\chi^2$ (no planet $-$ planet)', title=title)
    ax1.legend()

    # residuals vs time (averaged per transit to reduce clutter)
    ax2 = fig.add_subplot(2, 2, 3)
    year = df['t'] + T_REF
    g = pd.DataFrame({'yr': year, 'r5': fit['resid_5p'], 'orb': fit['orbit_al'],
                      'rk': fit['resid_orbit'], 'tr': df['transit_id']}).groupby('tr').mean()
    ax2.plot(g['yr'], g['r5'], 'o', ms=3, color='0.5', label='no-planet residuals')
    ax2.plot(g['yr'], g['orb'], '.', ms=4, color='C3', label='orbit model (along scan)')
    ax2.plot(g['yr'], g['rk'] - 3 * np.std(g['r5']), 'o', ms=3, color='C0',
             label='planet-model residuals (offset)')
    ax2.set(xlabel='Year', ylabel='Along-scan residual (mas)\n(transit means)')
    ax2.legend(fontsize=8)

    # sky-plane orbit (photocentre around barycentre); 1-D data plotted along scan direction
    ax3 = fig.add_subplot(2, 2, 4)
    tt = np.linspace(0, fit['P'] / DAYS_PER_YEAR, 500)
    X, Y = kepler_XY(tt, fit['P'], fit['e'], 0.0)
    ax3.plot(fit['B'] * X + fit['G'] * Y, fit['A'] * X + fit['F'] * Y, 'C3')
    X, Y = kepler_XY(df['t'], fit['P'], fit['e'], fit['T0_yr'] - T_REF)
    ra, de = fit['B'] * X + fit['G'] * Y, fit['A'] * X + fit['F'] * Y
    s, c = np.sin(np.radians(df['psi'])), np.cos(np.radians(df['psi']))
    d = pd.DataFrame({'ra': ra + fit['resid_orbit'] * s, 'de': de + fit['resid_orbit'] * c,
                      'tr': df['transit_id']}).groupby('tr').mean()
    ax3.plot(d['ra'], d['de'], 'o', ms=3, color='0.4', alpha=0.6, label='data (along-scan, transit means)')
    ax3.plot(0, 0, '+k')
    ax3.set(xlabel=r'$\Delta\alpha^*$ (mas)', ylabel=r'$\Delta\delta$ (mas)', aspect='equal')
    ax3.invert_xaxis()
    ax3.legend(fontsize=8)
    fig.tight_layout()
    return fig
