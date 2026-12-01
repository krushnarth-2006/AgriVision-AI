# Maharashtra location index

`maharashtra_geonames.csv` is a state-only index generated from the GeoNames India dump. It contains GeoNames populated places and administrative areas for GeoNames state ID `1264418` (India admin1 code `16`, Maharashtra), including coordinates and district/administrative labels where GeoNames provides them.

GeoNames data is provided under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: GeoNames (https://www.geonames.org/). The index was generated on 2026-11-30 with `scripts/build_maharashtra_locations.py`; rerun that script to refresh it from the current GeoNames dump.

Some GeoNames records label an administrative division rather than a district. The picker does not reinterpret such labels as districts; after a place is selected, the backend reverse-geocodes its coordinates to resolve the specific locality and district for display. Forecast coordinates remain those of the selected GeoNames record.
