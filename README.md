# Gaia DR4 epoch astrometry: planet orbit playground

A small notebook (`gaia_dr4_orbits.ipynb`) and one helper (`gaia_epoch.py`) for fitting
5 astrometric parameters + one Keplerian photocentre orbit (Thiele-Innes, grid over P, e, T0)
to Gaia DR4 along-scan epoch astrometry.

- **Now:** `SOURCE = "prerelease"` uses the 12-source [DR4 pre-release](https://www.cosmos.esa.int/web/gaia/dr4-prerelease).
  The XML is downloaded into `./data/` automatically if it is missing.
- **From 2 Dec 2026:** `SOURCE = "dr4"` with a DR3 source_id. The id is mapped to DR4 via `gaiadr4.dr3_neighbourhood`,
  and the epochs come from DataLink `EPOCH_ASTROMETRY` (names taken from the draft data model; check them on release day).

Requirements: numpy, scipy, pandas, matplotlib, astropy, astroquery.

Model and conventions follow ESA's [gaia-bhthree](https://github.com/esa/gaia-bhthree/tree/gaia-dr4-prerelease)
and [gaia-supdate](https://github.com/esa/gaia-supdate). Please follow the
[Gaia credits and citation instructions](https://www.cosmos.esa.int/web/gaia-users/credits).
