"""Extract frames from MP4 videos for the AI Vision dataset."""

from pathlib import Path
import argparse
import sys

import cv2
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_VIDEOS_DIR = PROJECT_ROOT / "data" / "raw_videos"
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "data" / "frames"
DEFAULT_METADATA_FILE = PROJECT_ROOT / "reports" / "frame_metadata.csv"
FRAME_INTERVAL = 30


def extract_frames(
    raw_videos_dir: Path = DEFAULT_RAW_VIDEOS_DIR,
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    metadata_file: Path = DEFAULT_METADATA_FILE,
    frame_interval: int = FRAME_INTERVAL,
) -> pd.DataFrame:
    """Extract frames and write metadata for every valid MP4 in the folder."""
    if frame_interval < 1:
        raise ValueError("frame_interval must be at least 1")

    raw_videos_dir = Path(raw_videos_dir)
    frames_dir = Path(frames_dir)
    metadata_file = Path(metadata_file)

    if not raw_videos_dir.is_dir():
        raise FileNotFoundError(
            f"Raw videos directory does not exist: {raw_videos_dir}"
        )

    frames_dir.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)

    # rglob finds MP4 files in subfolders too. Suffix.lower() accepts .MP4 as well.
    videos = sorted(
        (path for path in raw_videos_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".mp4"),
        key=lambda path: str(path).lower(),
    )
    if not videos:
        print(f"No MP4 videos found in {raw_videos_dir}")

    metadata_rows = []
    for video_path in videos:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            print(f"ERROR: Could not open video: {video_path}", file=sys.stderr)
            capture.release()
            continue

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = None

        frame_index = 0
        extracted_count = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                # Frame 0 is the first frame, then frames 30, 60, and so on.
                if frame_index % frame_interval == 0:
                    output_name = (
                        f"{video_path.stem}_frame_{frame_index:06d}.jpg"
                    )
                    output_path = frames_dir / output_name

                    if not cv2.imwrite(str(output_path), frame):
                        print(
                            f"ERROR: Could not save frame: {output_path}",
                            file=sys.stderr,
                        )
                    else:
                        timestamp_seconds = (
                            frame_index / fps if fps is not None else None
                        )
                        metadata_rows.append(
                            {
                                "video_file": str(
                                    video_path.relative_to(raw_videos_dir)
                                ).replace("\\", "/"),
                                "frame_file": output_path.name,
                                "frame_number": frame_index,
                                "timestamp_seconds": timestamp_seconds,
                            }
                        )
                        extracted_count += 1

                frame_index += 1

            if frame_index == 0:
                print(
                    f"ERROR: Video opened but contained no readable frames: {video_path}",
                    file=sys.stderr,
                )
            else:
                print(
                    f"{video_path.name}: extracted {extracted_count} frame(s)"
                )
        except Exception as exc:
            print(
                f"ERROR: Failed while processing {video_path}: {exc}",
                file=sys.stderr,
            )
        finally:
            capture.release()

    metadata = pd.DataFrame(
        metadata_rows,
        columns=[
            "video_file",
            "frame_file",
            "frame_number",
            "timestamp_seconds",
        ],
    )
    metadata.to_csv(metadata_file, index=False)
    print(f"Metadata saved to {metadata_file}")
    print(f"Extracted {len(metadata)} frame(s) in total")
    return metadata


def parse_args() -> argparse.Namespace:
    """Read optional command-line folder and interval settings."""
    parser = argparse.ArgumentParser(
        description="Extract JPG frames every 30 frames from MP4 videos."
    )
    parser.add_argument(
        "--raw-videos-dir",
        type=Path,
        default=DEFAULT_RAW_VIDEOS_DIR,
        help="Folder containing MP4 videos.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=DEFAULT_FRAMES_DIR,
        help="Folder in which JPG frames will be saved.",
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=DEFAULT_METADATA_FILE,
        help="CSV file for frame metadata.",
    )
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=FRAME_INTERVAL,
        help="Extract every N frames (default: 30).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        extract_frames(
            raw_videos_dir=args.raw_videos_dir,
            frames_dir=args.frames_dir,
            metadata_file=args.metadata_file,
            frame_interval=args.frame_interval,
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
