# Text-to-Speech

## Purpose
Generate spoken responses and Arabic poetry recitation.

## Build
docker build -t bahr-tts:v1 ./Second_Phase/TTS

## Tests
docker run --rm bahr-tts:v1 python -m unittest discover -s tests -v

## Status
Initial Docker build and offline tests passed.
Live Gemini TTS validation requires API credentials.
