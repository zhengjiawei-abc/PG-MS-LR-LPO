"""Download a large public file with resumable HTTP range chunks."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path


def content_length(url: str) -> int:
    for attempt in range(1, 7):
        result = subprocess.run(
            [
                "curl.exe",
                "-L",
                "-sS",
                "--fail",
                "-r",
                "0-0",
                "-D",
                "-",
                "-o",
                "NUL",
                url,
            ],
            capture_output=True,
            timeout=90,
            check=False,
        )
        if result.returncode == 0:
            headers = result.stdout.decode("latin-1", errors="replace")
            for line in headers.splitlines():
                if line.lower().startswith("content-range:"):
                    return int(line.rsplit("/", 1)[1])
            raise RuntimeError("server did not return Content-Range")
        if attempt == 6:
            raise RuntimeError(
                result.stderr.decode("utf-8", errors="replace")
            )
        print(f"retry size probe {attempt}", flush=True)
        time.sleep(min(2**attempt, 30))
    raise RuntimeError("could not determine remote file size")


def download_chunk(url: str, path: Path, start: int, end: int) -> None:
    expected = end - start + 1
    if path.exists() and path.stat().st_size > expected:
        with path.open("r+b") as handle:
            handle.truncate(expected)
    for attempt in range(1, 11):
        offset = path.stat().st_size if path.exists() else 0
        if offset >= expected:
            return
        with path.open("ab") as handle:
            result = subprocess.run(
                [
                    "curl.exe",
                    "-L",
                    "-sS",
                    "--fail",
                    "-r",
                    f"{start + offset}-{end}",
                    url,
                ],
                stdout=handle,
                stderr=subprocess.PIPE,
                timeout=600,
                check=False,
            )
        if path.stat().st_size == expected:
            return
        error = result.stderr.decode("utf-8", errors="replace")
        if attempt == 10:
            raise RuntimeError(
                f"chunk {path.name} incomplete at "
                f"{path.stat().st_size}/{expected}: {error}"
            )
        print(f"retry {attempt} {path.name}: {error}", flush=True)
        time.sleep(min(2**attempt, 30))


def file_hash(
    path: Path,
    algorithm: str,
    block_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--md5")
    parser.add_argument("--sha256")
    parser.add_argument("--connections", type=int, default=32)
    parser.add_argument("--chunk-mb", type=int, default=256)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = content_length(args.url)
    chunk_bytes = args.chunk_mb * 1024 * 1024
    chunks = []
    for index, start in enumerate(range(0, total, chunk_bytes)):
        end = min(start + chunk_bytes, total) - 1
        chunks.append(
            (
                index,
                start,
                end,
                args.output.with_suffix(args.output.suffix + f".part{index:03d}"),
            )
        )
    print(
        f"download {total / 1e9:.3f} GB in {len(chunks)} chunks, "
        f"{args.connections} connections",
        flush=True,
    )

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.connections) as pool:
        futures = {
            pool.submit(download_chunk, args.url, path, start, end):
            (index, start, end, path)
            for index, start, end, path in chunks
            if not (
                path.exists()
                and path.stat().st_size == end - start + 1
            )
        }
        while futures:
            done, _ = wait(
                futures,
                timeout=15,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                future.result()
                futures.pop(future)
            on_disk = sum(
                path.stat().st_size
                for _, _, _, path in chunks
                if path.exists()
            )
            elapsed = max(time.time() - started, 1e-9)
            print(
                f"progress {on_disk / 1e9:.3f}/{total / 1e9:.3f} GB "
                f"({on_disk / total:.1%}) "
                f"speed {on_disk / 1e6 / elapsed:.2f} MB/s",
                flush=True,
            )

    with args.output.open("wb") as output:
        for _, _, _, path in chunks:
            with path.open("rb") as source:
                while True:
                    block = source.read(8 * 1024 * 1024)
                    if not block:
                        break
                    output.write(block)

    if args.md5:
        actual_md5 = file_hash(args.output, "md5")
        print(f"md5 {actual_md5}", flush=True)
        if actual_md5.lower() != args.md5.lower():
            raise RuntimeError(
                f"MD5 mismatch: expected {args.md5}, got {actual_md5}"
            )
    if args.sha256:
        actual_sha256 = file_hash(args.output, "sha256")
        print(f"sha256 {actual_sha256}", flush=True)
        if actual_sha256.lower() != args.sha256.lower():
            raise RuntimeError(
                "SHA256 mismatch: "
                f"expected {args.sha256}, got {actual_sha256}"
            )
    if not args.md5 and not args.sha256:
        print(f"size {args.output.stat().st_size} bytes", flush=True)
    for _, _, _, path in chunks:
        path.unlink(missing_ok=True)
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
