# Data and upstream software attribution

Original study code is licensed under the root MIT license. The following included materials retain their source licenses and attribution.

## Meinong observations and Gentoo implementation

The unchanged Meinong observation files in `data/meinong/raw/` and the implementation in `vendor/gentoo/` come from Eric Szymanski, Eric Hetland, and Luke Szymanski's Gentoo release, archived at [Zenodo record 18850261](https://doi.org/10.5281/zenodo.18850261) and linked to the [GitHub v0.1.3 tag](https://github.com/edszyman/Gentoo/tree/v0.1.3). The source MIT copyright notice is retained in `data/meinong/raw/LICENSE.Gentoo` and `vendor/gentoo/LICENSE`. The upstream software copyright is “2026 edszyman.”

The record has an internal version-label discrepancy: its metadata states **0.1.1**, while its archived filename is **edszyman/Gentoo-v0.1.3.zip**, its release link identifies **v0.1.3**, and the ZIP root is **edszyman-Gentoo-63875bf/**. All 82 files in that Zenodo archive and the downloaded GitHub v0.1.3 tag archive were verified byte-identical after removing their different root-directory names. This package identifies the actual archived release/tag and preserves the record DOI.

| Archive identifier | Verified value |
|---|---|
| Zenodo archive MD5 | `3bc50dc785a5f8babed26ec160c17bfe` |
| Zenodo archive SHA256 | `dfcd423ccdc0218a84a2df79755f314d2f237a2ca105654c731657082e4c9dfe` |
| GitHub tag archive SHA256 | `8aaf161ddb547f74757e157200df0c96ea51026040fed1bf21639d64a086874c` |

Associated publications:

- E. D. Szymanski, L. J. Szymanski, and E. A. Hetland, “Geodetic data fusion using multi-output sparse Gaussian processes,” *Geophysical Journal International*, 246(1), ggag109, 2026. [DOI](https://doi.org/10.1093/gji/ggag109).
- E. D. Szymanski, E. A. Hetland, and P. He, “Revisiting the 2010 Jiashian and 2016 Meinong Earthquakes in Taiwan: Geodetic Evidence for Shared Eastward-Dipping Ramp Fault,” *Bulletin of the Seismological Society of America*, 116(1), 111–132, 2026. [DOI](https://doi.org/10.1785/0120250050).
- M.-H. Huang, H. Tung, E. J. Fielding, H.-H. Huang, C. Liang, C. Huang, and J.-C. Hu, “Multiple fault slip triggered above the 2016 Mw 6.4 MeiNong earthquake in Taiwan,” *Geophysical Research Letters*, 43(14), 7459–7467, 2016. [DOI](https://doi.org/10.1002/2016GL069351).

Canonical derivatives add geographic coordinates, stable row IDs, nearby SAR sampling and validation eligibility. The 1-km subset resamples the same observations with a tighter radius. The included vendor Python source is unchanged; study-specific baseline handling is implemented in `src/gentoo_baseline.py`. `vendor/gentoo/UPSTREAM.json` records hashes of the upstream modules.

## Ridgecrest Sentinel-1 observations

The original grids and look-vector/displacement tables in `data/ridgecrest/raw/` are from Kang Wang and Roland Bürgmann, [“Co- and early postseismic deformation due to the 2019 Ridgecrest earthquake sequence constrained by Sentinel-1 and COSMO-SkyMed SAR data,” Zenodo record 3475633](https://doi.org/10.5281/zenodo.3475633), 2019. The dataset license is [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The downloaded `Ridgecrest_SAR.zip` archive has verified MD5 `07f66e9e041453c5c5b1bb975f4111e7`.

The associated publication is K. Wang and R. Bürgmann, “Co- and Early Postseismic Deformation Due to the 2019 Ridgecrest Earthquake Sequence Constrained by Sentinel-1 and COSMO-SkyMed SAR Data,” *Seismological Research Letters*, 91(4), 1998–2009, 2020. [DOI](https://doi.org/10.1785/0220190299).

This package uses the ascending ASC64 July 4–10, 2019, and descending DES71 July 4–16, 2019, Sentinel-1 displacement products. Canonical derivatives sample nearby valid raster pixels, thin the full maps for comparator input, and approximate viewing geometry with a quadratic fit to source look vectors. Source and transformation details are retained in `data/ridgecrest/provenance.json`.

## Ridgecrest GNSS observations

The unchanged `GPS_Mainshock.lldet` and `GPS_Foreshock.lldet` files are from Yajun Zhang and Xiaohua Xu, [Zenodo record 17107180](https://doi.org/10.5281/zenodo.17107180), 2025, associated with “Constraining shallow slip deficit with phase gradient data,” *Geophysical Journal International*, 244(1), ggaf427, 2026. [Article DOI](https://doi.org/10.1093/gji/ggaf427). The dataset license is [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The downloaded archive has verified MD5 `090fc14d9fca52f9fd6d630ee310cd29`.

Canonical derivatives sum foreshock and mainshock offsets, convert millimeters to meters, combine standard errors in quadrature under an explicit independence approximation, and match station locations to radar observations. The geometry-domain sensitivity selects stations by the source viewing-geometry bounding boxes. These transformations preserve the source attribution; they do not replace the original data license.

## Numerical dependency

The installed [okada-wrapper 24.6.15](https://pypi.org/project/okada-wrapper/24.6.15/) dependency by Ben Thompson is MIT-licensed and wraps the original Okada displacement routines. Its scientific basis is Y. Okada, “Internal deformation due to shear and tensile faults in a half-space,” *Bulletin of the Seismological Society of America*, 82(2), 1018–1040, 1992. [DOI](https://doi.org/10.1785/BSSA0820021018).

## Integrity manifest

`manifests/source_sha256.json` lists every included original observation file, source notice, and upstream implementation file by relative path and SHA256. Run `python verify_sources.py` to check them. Derived observations retain their original-source identifiers and processing descriptions in the corresponding `provenance.json` files.
