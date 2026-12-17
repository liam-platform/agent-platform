import argparse
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the notes agent a question.")
    parser.add_argument("task")
    parser.add_argument("--url", default=os.getenv("AGENT_URL", "http://127.0.0.1:8000"))
    args = parser.parse_args()
    token = os.getenv("AGENT_API_TOKEN")
    if not token:
        parser.error("Set AGENT_API_TOKEN")
    url = urlsplit(args.url)
    if url.scheme != "https" and (
        url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}
    ):
        parser.error("Use HTTPS or a loopback URL, such as an SSH tunnel")
    request = Request(
        args.url.rstrip("/") + "/runs",
        data=json.dumps({"task": args.task}).encode(),
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as exc:
        print(f"Agent API returned HTTP {exc.code}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError) as exc:
        print(f"Agent API connection failed: {exc}", file=sys.stderr)
        return 1
    print(f"Run {result['id']}", file=sys.stderr)
    if result["status"] != "completed":
        print(f"Run failed: {result['error']}", file=sys.stderr)
        return 1
    print(result["answer"])
    if result["sources"]:
        print("\nNotes read: " + ", ".join(result["sources"]))
    return 0
