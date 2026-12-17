"""Download missing public assets and verify the exact bytes before use."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import time
import http.client


def verify(root, endpoint):
    expected = json.loads(Path("docs/inputs-v4.json").read_text())
    for file, digest in expected.items():
        path = root / file
        if not path.exists():
            base = (
                "datasets/C-Tianyu/NanoJev-Data/resolve/main/games_v4/data/local_maze_v1"
                if file.startswith("data/")
                else "jingyaogong/minimind2-small/resolve/main"
            )
            url = f"{endpoint.rstrip('/')}/{base}/{path.name}"
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=120) as response:
                        content = response.read()
                    break
                except (OSError, http.client.HTTPException) as exc:
                    if attempt == 3:
                        raise
                    print("Retry", url, exc, flush=True)
                    time.sleep(2**attempt)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Snapshot differs at {url}. Expected SHA256 {digest}")
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Existing input differs at {path}. Original retained.")
        print("OK", file, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--root", type=Path, default=Path("."))
    opts = parser.parse_args()
    verify(opts.root, opts.endpoint)
