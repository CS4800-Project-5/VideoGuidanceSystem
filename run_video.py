#!/usr/bin/env python3
"""Run the full perception pipeline on a video file or webcam, without ROS or a ZED.

For testing and tuning detection, tracking and re-identification on recorded footage, on any
computer (the same code the ROS node runs). Shows the operator display, optionally saves an
annotated video, and prints a summary at the end.

    ~/yolo_ros2_env/bin/python run_video.py my_video.mp4
    ~/yolo_ros2_env/bin/python run_video.py 0                         # webcam 0
    ~/yolo_ros2_env/bin/python run_video.py clip.mp4 --save out.mp4 --no-window
    ~/yolo_ros2_env/bin/python run_video.py clip.mp4 --web 8080       # watch at http://localhost:8080
    ~/yolo_ros2_env/bin/python run_video.py clip.mp4 --stride 3       # every 3rd frame (low FPS test)

Keys in the window: H help, P people list, T trails, S snapshot, F fullscreen, Q quit.
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import cv2  # noqa: E402

from display import Display  # noqa: E402
from pipeline import Pipeline, PipelineConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file, or a webcam number such as 0")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda:0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--tracker", default=os.path.join(HERE, "botsort_jetson.yaml"))
    ap.add_argument("--tracker-reid", default="auto", help="give BoT-SORT appearance features: auto | true | false")
    ap.add_argument("--no-reid", action="store_true", help="turn re-identification off")
    ap.add_argument("--reid-threshold", type=float, default=-1.0)
    ap.add_argument("--no-dedup", action="store_true", help="keep YOLO's duplicate boxes")
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--stale-timeout", type=float, default=3.0)
    ap.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    ap.add_argument("--start", type=float, default=0.0, help="start at this second")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds of video")
    ap.add_argument("--save", help="write the annotated video here (.mp4)")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--web", type=int, default=0, help="also serve the web dashboard on this port")
    ap.add_argument("--realtime", action="store_true", help="play at the video's speed, not as fast as possible")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.start > 0 and not isinstance(source, int):
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)

    os.chdir(HERE)   # model weights live in (and download to) the repo folder
    cfg = PipelineConfig(model=args.model, device=args.device, imgsz=args.imgsz, conf=args.conf,
                         tracker=args.tracker, tracker_reid=args.tracker_reid, reid=not args.no_reid,
                         reid_threshold=args.reid_threshold, dedup=not args.no_dedup,
                         min_hits=args.min_hits, stale_timeout=args.stale_timeout)
    pipeline = Pipeline(cfg)
    display = Display(window=not args.no_window, web_port=args.web, title="VideoGuidanceSystem (video)")
    writer = None
    live = isinstance(source, int)

    index, processed, start_wall = -1, 0, time.monotonic()
    ids, duplicates, total_ms = set(), 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if index % max(1, args.stride):
                continue
            stamp = (time.monotonic() - start_wall) if live else args.start + index / fps_in
            if args.duration and stamp - args.start > args.duration:
                break
            t0 = time.perf_counter()
            result = pipeline.process(frame, stamp)
            ms = (time.perf_counter() - t0) * 1000
            total_ms += ms
            processed += 1
            ids |= {p.person_id for p in result.people}
            duplicates += result.duplicates_removed
            for event in result.events:
                print(f"[{stamp:7.1f}s] ID {event.person_id} {event.kind}: {event.describe()}")
                display.event(event)
            image, action = display.show(frame, result, pipeline.identity, backend=pipeline.detector.describe(),
                                         camera=str(args.source), latency_ms=ms, render=bool(args.save))
            if args.save and image is not None:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps_in / max(1, args.stride), (image.shape[1], image.shape[0]))
                writer.write(image)
            if action == "quit":
                break
            if args.realtime and not live:
                behind = (index / fps_in) - (time.monotonic() - start_wall)
                if behind > 0:
                    time.sleep(behind)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        display.close()

    if processed:
        print(f"\n{processed} frames, {total_ms / processed:.0f} ms per frame "
              f"({1000 * processed / total_ms:.1f} fps) with {pipeline.describe()}")
        print(f"{len(ids)} different person IDs; {duplicates} duplicate boxes removed")
        if args.save:
            print(f"Annotated video: {args.save}")


if __name__ == "__main__":
    main()
