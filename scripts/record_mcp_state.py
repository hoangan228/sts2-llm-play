"""Record live game states from the STS2 MCP HTTP server (recorder v1).

Two modes:
  poll (default) — GET /api/v1/singleplayer every --interval seconds; captures
      state changes but can miss intermediate states of fast plays.
  stream (--stream) — event-driven long-poll via GET /api/v1/wait_state?hash=X:
      the server blocks until its state differs from our hash, so EVERY
      transition arrives exactly once in order — including the fast plays
      inside long boss fights that polling misses (the BC boss-data gap).

Entries are JSONL ({t, sha1, state}) compatible with
build_bc_combat_dataset.py in both modes.

Not the trained policy; data collection for behavior cloning only.
"""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path


def poll_record(out, args, stop):
    last_hash, n_saved, n_polled, errors = None, 0, 0, 0
    print(f'poll recording -> {out} (interval {args.interval}s)')
    with out.open('a', encoding='utf-8') as f:
        while not stop.exists():
            try:
                with urllib.request.urlopen(args.url, timeout=5) as r:
                    raw = r.read().decode('utf-8')
                n_polled += 1
                h = hashlib.sha1(raw.encode()).hexdigest()
                if h != last_hash:
                    entry = dict(t=time.strftime('%Y-%m-%dT%H:%M:%S'),
                                 sha1=h, state=json.loads(raw))
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    f.flush()
                    last_hash = h
                    n_saved += 1
            except Exception as e:
                errors += 1
                if errors % 10 == 1:
                    print(f'poll error #{errors}: {e}', flush=True)
            time.sleep(args.interval)
    print(f'done: polled={n_polled} saved={n_saved} errors={errors}')


def stream_record(out, args, stop):
    base = args.url.rsplit('/api/v1/', 1)[0] + '/api/v1'
    last_hash = None
    n_saved, errors = 0, 0
    print(f'stream recording -> {out} (long-poll {base}/wait_state)')
    with out.open('a', encoding='utf-8') as f:
        while not stop.exists():
            try:
                q = f'{base}/wait_state' + (f'?hash={last_hash}' if last_hash else '')
                with urllib.request.urlopen(q, timeout=40) as r:
                    data = json.loads(r.read().decode('utf-8'))
                h = data.get('hash')
                state = data.get('state')
                if h and h != last_hash and state is not None:
                    entry = dict(t=time.strftime('%Y-%m-%dT%H:%M:%S'),
                                 sha1=h, state=state)
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    f.flush()
                    last_hash = h
                    n_saved += 1
            except Exception as e:
                errors += 1
                if errors % 10 == 1:
                    print(f'stream error #{errors}: {e}', flush=True)
                time.sleep(2)
    print(f'done: saved={n_saved} errors={errors}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:15526/api/v1/singleplayer')
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stop-file', default='worktmp/mcp_recording.stop',
                        help='create this file to stop recording')
    parser.add_argument('--stream', action='store_true',
                        help='event-driven long-poll capture (requires the '
                             'streaming mod build)')
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    stop = Path(args.stop_file)
    if stop.exists():
        stop.unlink()

    if args.stream:
        stream_record(out, args, stop)
    else:
        poll_record(out, args, stop)


if __name__ == '__main__':
    main()
