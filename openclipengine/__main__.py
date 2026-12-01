"""OpenClipEngine command-line interface."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import media, highlights, layout, render, transcribe, qa

VERSION = "0.1.0-dev"


def clip(args):
    source = Path(args.source).expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(source)

    if args.count < 1 or args.duration < 1:
        raise ValueError("Count and duration must be positive")

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    print("[1/6] Analysing source video...")
    info = media.probe(source)

    print(json.dumps(info, indent=2))

    print("[2/6] Detecting highlights...")
    loud = (
        media.loudness_per_second(source)
        if info["has_audio"]
        else np.array([])
    )

    cuts = media.scene_cuts(source)

    score, feats = highlights.per_second_score(
        loud, cuts, info["duration"]
    )

    candidates = highlights.pick_windows(
        score, feats, args.duration,
        args.count * 3, info["duration"]
    )

    if not candidates:
        raise RuntimeError("No suitable highlights found")

    print("[3/6] Analysing speech...")

    for c in candidates:
        c["words"] = []
        c["hook"] = None

        if info["has_audio"] and not args.no_speech:
            c["words"] = transcribe.transcribe_window(
                source, c["start"], c["end"] - c["start"]
            )

            bonus, reasons, hook = highlights.speech_bonus(
                c["words"], c["end"] - c["start"]
            )

            c["score"] += bonus
            c["reasons"] += reasons
            c["hook"] = hook

    candidates.sort(key=lambda c: -c["score"])

    results = []

    for i, c in enumerate(candidates[:args.count], 1):
        folder = output / f"clip_{i:03d}"
        folder.mkdir(exist_ok=False)

        print(f"[4/6] Planning layout for clip {i}...")

        plan = layout.plan_layout(
            source, c["start"], c["end"],
            {"split": args.layout}
        )

        (folder / "layout.json").write_text(
            json.dumps(plan, indent=2)
        )

        (folder / "words.json").write_text(
            json.dumps(c["words"], indent=2)
        )

        lines = render.words_to_lines(c["words"])

        srt = folder / "captions.srt"
        ass = folder / "captions.ass"
        mp4 = folder / "clip.mp4"

        render.write_srt(lines, srt)

        style = {}

        if plan["mode"] == "split":
            style["hook_margin"] = plan["top_h"] + 30

        render.write_ass(lines, c["hook"], ass, style)

        print(f"[5/6] Rendering clip {i}...")

        render.render(
            source, c["start"], c["end"],
            ass, mp4, True, plan
        )

        print(f"[6/6] Quality assurance for clip {i}...")

        report = None

        if not args.skip_qa:
            report = qa.check_clip(
                source, mp4,
                c["start"], c["end"],
                sync=not args.no_speech
            )

        results.append({
            "file": str(mp4),
            "start": c["start"],
            "end": c["end"],
            "score": c["score"],
            "reasons": c["reasons"],
            "qa_pass": (
                report["all_pass"]
                if report is not None else None
            )
        })

        print(f"EXPORTED: {mp4}")

    (output / "results.json").write_text(
        json.dumps(results, indent=2)
    )

    print(f"Completed: {len(results)} clips")
    print(f"Output: {output}")


def main():
    parser = argparse.ArgumentParser(
        prog="openclipengine",
        description="Local intelligent video clipping engine"
    )

    parser.add_argument(
        "--version", action="version", version=VERSION
    )

    commands = parser.add_subparsers(
        dest="command", required=True
    )

    cmd = commands.add_parser(
        "clip", help="Detect and render video highlights"
    )

    cmd.add_argument("source")
    cmd.add_argument("--count", type=int, default=3)
    cmd.add_argument("--duration", type=int, default=30)
    cmd.add_argument("--output", default="output")
    cmd.add_argument(
        "--layout", choices=["auto", "on", "off"],
        default="auto"
    )
    cmd.add_argument("--no-speech", action="store_true")
    cmd.add_argument("--skip-qa", action="store_true")
    cmd.set_defaults(func=clip)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
