# Gaia DR4 epoch astrometry: planet orbit playground

Two notebooks and one helper (`gaia_epoch.py`) for fitting
5 astrometric parameters + one Keplerian photocentre orbit (Thiele-Innes, grid over P, e, T0)
to Gaia DR4 along-scan epoch astrometry.

- `gaia_dr4_prerelease_orbits.ipynb`: `SOURCE = "prerelease"` uses the 12-source [DR4 pre-release](https://www.cosmos.esa.int/web/gaia/dr4-prerelease).
  The XML is downloaded into `./data/` automatically if it is missing.
- `gaia_dr4_orbits.ipynb`: the same analysis on the full Gaia DR4 release (`SOURCE = "dr4"`), for the same sources, with the
  epochs from DataLink `EPOCH_ASTROMETRY`. Pre-release names map straight to their DR4 source_id; other stars can be given as a
  DR3 source_id (mapped via `gaiadr4.dr3_neighbourhood`) or a name. It also plots the DR4 G/BP/RP light curves,
  per-transit RVS radial velocities, mean RVS spectra and mean BP/RP spectra.

Requirements: numpy, scipy, pandas, matplotlib, astropy, astroquery; gaiaxpy (optional, for the BP/RP spectra).

Model and conventions follow ESA's [gaia-bhthree](https://github.com/esa/gaia-bhthree/tree/gaia-dr4-prerelease)
and [gaia-supdate](https://github.com/esa/gaia-supdate). Please follow the
[Gaia credits and citation instructions](https://www.cosmos.esa.int/web/gaia-users/credits).
