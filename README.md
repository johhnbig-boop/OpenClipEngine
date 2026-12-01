# OpenClipEngine

An open-source, local-first video processing engine for
automatic highlight detection, transcription, intelligent
framing and vertical video generation.

## Features

- Automatic highlight detection using measurable signals
- Audio and scene-change analysis
- Local AI transcription using Faster Whisper
- Automatic subtitle generation
- Face-camera detection and intelligent framing
- 1080x1920 vertical video rendering
- Automated quality assurance
- Structured JSON processing reports
- No mandatory paid API or cloud subscription

## Architecture

Video input
    -> Media analysis
    -> Highlight detection
    -> Speech transcription
    -> Intelligent framing
    -> Caption generation
    -> Video rendering
    -> Quality assurance

## Requirements

- Python 3.10 or newer (intended compatibility)
- FFmpeg and FFprobe available on PATH
- Internet access for initial dependency and model downloads

Python 3.12 has been tested on Intel macOS.

## Installation

Clone this repository, enter its directory and run:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -e .

On Windows, activate the environment using:

    .venv\Scripts\activate

Some platforms may require additional native dependencies
or compatible prebuilt OpenCV packages.

## Usage

    openclipengine clip input.mp4 --count 3 --duration 30

Generate a clip without speech recognition:

    openclipengine clip input.mp4 --count 1 --duration 15 \
        --no-speech --skip-qa

Display available options:

    openclipengine --help
    openclipengine clip --help

## Verified Development Benchmarks

Tested on a 2017 Intel MacBook Pro:

- Output resolution: 1080x1920
- Video codec: H.264
- Audio codec: AAC
- Successful 10-second video export
- Automatic layout fallback verified
- Speech test: all QA checks passed
- Median caption deviation: 0.02 seconds
- Maximum caption deviation: 0.08 seconds
- Automated highlight tests: 6 passed

These are initial development results, not universal
performance or accuracy guarantees.

## Development

    python -m pip install -e ".[dev]"
    python -m pytest tests/ -v

## Limitations

Highlight selection uses measurable audio, scene and
speech signals. It does not understand every event
or guarantee viral content.

Automatic face-camera tracking requires further validation.
Clean installation and cross-platform testing are ongoing.

Only process footage you own or have permission to use.

## Privacy

Video processing is performed locally. Initial dependency
and model downloads may contact external repositories.

## Project Status

Early development: v0.1.0-dev

Created by Jonathan Alexander.

Contributions, reproducible bug reports and constructive
technical feedback are welcome.
