# ASR and Text Grounding

## Purpose
Arabic text cleaning, diacritics handling,
and normalization for poetry lookup.

## Build
docker build -t bahr-asr:v1 ./Second_Phase/ASR

## Tests
docker run --rm bahr-asr:v1

## Status
Grounding implementation is available.
Full ASR implementation is pending.
The updated source structure requires revalidation.
