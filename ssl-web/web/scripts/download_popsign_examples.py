"""Download original PopSign clips for the SignSpeak Lite vocabulary.

Usage from the repo root:
    py ssl-web/web/scripts/download_popsign_examples.py

The official server only offers per-word tar archives. This script streams
each archive and stops as soon as it has extracted the requested MP4s. By
default it keeps the learning page's one-file-per-word layout; use
--clips-per-word 2 and --output-dir data/test-videos for a separate test set.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath


DATASET = "popsign_v1_0"
CATEGORY = "game"
DEFAULT_SPLIT = "test"
WORDS = (
    "hello", "bye", "please", "thankyou", "yes", "no", "where", "who",
    "drink", "food", "hungry", "sick", "mom", "dad", "happy", "sad",
    "like", "now", "later", "tomorrow",
)
DESTINATION = Path(__file__).resolve().parents[1] / "public" / "examples"


def extract_clips_from_stream(stream, word: str, output_dir: Path, clips_per_word: int) -> int:
    """Read a tar stream and stop as soon as the requested MP4s are written."""
    extracted = 0
    try:
        with tarfile.open(fileobj=stream, mode="r|*") as bundle:
            for member in bundle:
                if not member.isfile() or PurePosixPath(member.name).suffix.lower() != ".mp4":
                    continue
                source = bundle.extractfile(member)
                if source is None:
                    continue
                extracted += 1
                filename = f"{word}.mp4" if clips_per_word == 1 else f"{word}_{extracted:02d}.mp4"
                with source, (output_dir / filename).open("wb") as output:
                    shutil.copyfileobj(source, output)
                print(f"  Saved {filename}", flush=True)
                if extracted >= clips_per_word:
                    break
    except tarfile.TarError as error:
        raise RuntimeError(f"Could not read the {word} archive: {error}") from error
    return extracted


def download_clips(word: str, split: str, output_dir: Path, clips_per_word: int) -> None:
    url = (
        f"https://signdata.cc.gatech.edu/data/{DATASET}/"
        f"{CATEGORY}/{split}/{word}.tar"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Streaming archive; stopping after {clips_per_word} clip(s)...", flush=True)
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        # curl uses Windows' certificate store, and writes its progress bar to stderr.
        command = [curl, "--fail", "--location", "--silent", "--show-error", "--progress-bar", url]
        process = subprocess.Popen(command, stdout=subprocess.PIPE)
        extracted = 0
        try:
            if process.stdout is None:
                raise RuntimeError("Could not open the download stream")
            extracted = extract_clips_from_stream(process.stdout, word, output_dir, clips_per_word)
            if extracted < clips_per_word:
                return_code = process.wait()
                if return_code != 0:
                    raise RuntimeError(f"curl could not download {word} ({split}); check your connection")
                raise RuntimeError(
                    f"The {word} archive contains only {extracted} MP4 clip(s), "
                    f"but {clips_per_word} were requested"
                )
        except KeyboardInterrupt:
            print("\n  Download cancelled.", file=sys.stderr, flush=True)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdout is not None:
                process.stdout.close()
        return

    request = urllib.request.Request(url, headers={"User-Agent": "SignSpeakLite/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            extracted = extract_clips_from_stream(response, word, output_dir, clips_per_word)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Server returned HTTP {error.code} for {word} ({split})") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach the PopSign server: {error.reason}") from error
    if extracted < clips_per_word:
        raise RuntimeError(
            f"The {word} archive contains only {extracted} MP4 clip(s), "
            f"but {clips_per_word} were requested"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default=DEFAULT_SPLIT)
    parser.add_argument("--words", nargs="+", choices=WORDS, default=WORDS,
                        help="Download only selected vocabulary words (default: all 20)")
    parser.add_argument("--clips-per-word", type=int, default=1,
                        help="Number of clips to extract from each word archive (default: 1)")
    parser.add_argument("--output-dir", type=Path, default=DESTINATION,
                        help=f"Directory for downloaded videos (default: {DESTINATION})")
    args = parser.parse_args()

    if args.clips_per_word < 1:
        parser.error("--clips-per-word must be at least 1")
    print(f"Saving up to {args.clips_per_word} original signer clip(s) per word to: {args.output_dir.resolve()}")
    print(f"Dataset split: {args.split}. Each archive is streamed only until the requested clips are found.\n")
    try:
        for index, word in enumerate(args.words, start=1):
            print(f"[{index}/{len(args.words)}] {word}")
            download_clips(word, args.split, args.output_dir, args.clips_per_word)
        print(f"\nDone. The clips are ready in {args.output_dir.resolve()}.")
        return 0
    except (OSError, RuntimeError) as error:
        print(f"\nDownload stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
