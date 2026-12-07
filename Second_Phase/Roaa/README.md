# Poetry Lookup

## Purpose
Arabic classical poetry lookup, text normalization,
meter lookup, and tafeelah sequence matching.

## Build
docker build -t bahr-lookup:v1 ./Second_Phase/Roaa

## Run
docker run --rm bahr-lookup:v1

## Tests
docker run --rm bahr-lookup:v1 python -m unittest discover -s tests -v

## Status
Initial build and tests passed.
Full-dataset and integration validation are pending.
