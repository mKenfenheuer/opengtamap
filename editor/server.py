#!/usr/bin/env python3
"""Local server for the Leonida map editor.

    python3 editor/server.py [--port 8765]

then open http://localhost:8765. Run it with a Python that has numpy, scipy,
scikit-image and opencv-python-headless installed (the map tools' venv) to get
trace-along, the line mode that follows a road on the poster; with plain
python3 everything else works and lines stay as clicked.

It serves the editor, the official map tiles from build/gtadb-tiles, and one
data file, data/leonida.geojson, which the editor reads on load and writes
back on every change. That file is the source of truth for the drawn map and
is meant to be committed: hours of tracing should live in git, not in a
browser's local storage. The editor keeps a local-storage copy as well, but
only as a lifeboat for when this server is not running.

Every save goes through a temporary file and a rename, so a crash mid-write
leaves the previous version intact, and at most once a minute the previous
version is also copied to build/backups/ (gitignored; the newest 200 are
kept). It listens on 127.0.0.1 only: it writes files on request and has no
notion of who is asking.
"""
import argparse, json, os, shutil, sys, time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data', 'leonida.geojson')
CRS = os.path.join(ROOT, 'data', 'crs.json')
# the official in-game map, re-cut for the editor by tools/gtadb_tiles.py
# (GTADB, CC BY 4.0). The poster tiles are in a different coordinate system
# and are no longer served.
TILES = os.path.join(ROOT, 'build', 'gtadb-tiles')
BACKUPS = os.path.join(ROOT, 'build', 'backups')
last_backup = 0.0


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def translate_path(self, path):
        for prefix, base in (('/tiles/', TILES),):
            if path.startswith(prefix):
                rel = os.path.normpath(path[len(prefix):].split('?')[0]).lstrip('/')
                if rel.startswith('..'):
                    return os.path.join(HERE, '__nope__')
                return os.path.join(base, rel)
        return super().translate_path(path)

    def end_headers(self):
        # The editor's own files change while someone is working on them;
        # tiles do not.
        if not self.path.startswith('/tiles'):
            self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def _json(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        if getattr(self, '_modified', None):
            self.send_header('X-Modified', str(self._modified))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == '/api/data':
            # the file's age lets the editor tell a stale browser copy from a newer one
            self._modified = int(os.path.getmtime(DATA) * 1000)
            return self._json(200, json.load(open(DATA)))
        if self.path == '/api/crs':
            return self._json(200, json.load(open(CRS)))
        if self.path.startswith('/tiles') and not os.path.exists(self.translate_path(self.path)):
            # Outside the poster: an empty response, not a 404 in the console
            # for every tile at the edge of the map.
            self.send_response(204); self.end_headers(); return
        return super().do_GET()

    def do_POST(self):
        global last_backup
        if self.path == '/api/trace':
            # trace-along (editor/trace.py): needs numpy, scipy,
            # scikit-image and opencv; without them the editor keeps the
            # clicked points and says why
            try:
                import trace as tracer
            except ImportError as e:
                return self._json(501, {'error': f'trace-along needs {e.name}; run the server with the map tools venv'})
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            try:
                return self._json(200, tracer.trace(body['points']))
            except Exception as e:
                return self._json(500, {'error': f'{type(e).__name__}: {e}'})
        if self.path != '/api/data':
            return self._json(404, {'error': 'not found'})
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        try:
            fc = json.loads(body)
            assert fc.get('type') == 'FeatureCollection' and isinstance(fc.get('features'), list)
        except Exception as e:
            return self._json(400, {'error': f'not a FeatureCollection: {e}'})
        now = time.time()
        if now - last_backup > 60 and os.path.exists(DATA):
            os.makedirs(BACKUPS, exist_ok=True)
            shutil.copy2(DATA, os.path.join(BACKUPS, time.strftime('leonida-%Y%m%d-%H%M%S.geojson')))
            for old in sorted(os.listdir(BACKUPS))[:-200]:
                os.remove(os.path.join(BACKUPS, old))
            last_backup = now
        tmp = DATA + '.tmp'
        with open(tmp, 'w') as f:
            # One feature per line: a diff of a tracing session then shows
            # which features changed instead of one rewritten line.
            f.write('{"type": "FeatureCollection", "features": [\n')
            f.write(',\n'.join(json.dumps(ft, separators=(',', ':')) for ft in fc['features']))
            f.write('\n]}\n')
        os.replace(tmp, DATA)
        return self._json(200, {'saved': len(fc['features']), 'at': time.strftime('%H:%M:%S')})

    def log_message(self, fmt, *args):
        if not self.path.startswith('/tiles'):
            super().log_message(fmt, *args)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    port = ap.parse_args().port
    if not os.path.isdir(TILES):
        print('No map tiles yet: run python3 tools/gtadb_tiles.py first.')
    print(f'Leonida map editor on http://localhost:{port}')
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
