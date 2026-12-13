#!/usr/bin/env python3
"""OpenGTAMap: the map website, its editor and its API, on the local network.

    python3 osm/server.py [--port 8800] [--db osm/leonida.db]

Then open http://<this computer's address>:8800/ in a browser on the network.

It works like openstreetmap.org on a small scale:
- people sign up and log in (auth.py); every edit is made by a user and kept
  with its author;
- /edit is iD, the editor of openstreetmap.org (ISC licence), logged in as
  the user of the page; it talks to the API below, as do other OSM editors
  that log in with OAuth 2 (JOSM, for example);
- /api/0.6/ is the OpenStreetMap API 0.6 for map data, changesets, users and
  history (api.py), backed by the PostgreSQL database (osmdb.py);
- /history, /changeset/N, /node|way|relation/N and /user/NAME show who
  changed what, with every earlier version of every element;
- /vt/{z}/{x}/{y}.pbf is the map itself, as vector tiles rendered from the
  database (tiles.py), which the website draws with MapLibre.

Also served: the GTADB map tiles as background (build/gtadb-tiles, from
tools/gtadb_tiles.py, enlarged on the fly beyond zoom 18), and iD,
Leaflet and two small libraries from build/id (osm/fetch_id.sh).
"""
import argparse, contextlib, json, mimetypes, os, re, socket, sys, threading, time, urllib.parse
import xml.etree.ElementTree as ET
from http.cookies import SimpleCookie
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import osmdb, auth, api, pages, tiles, discord, mail

# paths and hosting, overridable from the environment (see docker-compose.yml)
VENDOR = os.environ.get('OGM_VENDOR') or os.path.join(ROOT, 'build', 'id')
ID_DIST = os.path.join(VENDOR, 'package', 'dist')
POLYCLIP = os.path.join(VENDOR, 'pc', 'package', 'dist', 'polygon-clipping.umd.min.js')
AESJS = os.path.join(VENDOR, 'aes', 'package', 'index.js')
LEAFLET = os.path.join(VENDOR, 'leaflet', 'package', 'dist')
MAPLIBRE = os.path.join(VENDOR, 'maplibre', 'package', 'dist')
TILES = os.environ.get('OGM_TILES') or os.path.join(ROOT, 'build', 'gtadb-tiles')
CANONICAL_HOST = os.environ.get('OGM_CANONICAL_HOST', '')        # e.g. opengtamap.org
EDITOR_HOST = os.environ.get('OGM_EDITOR_HOST', '')              # e.g. editor.opengtamap.org
# the reverse proxies whose X-Forwarded-* headers are believed (Traefik)
TRUSTED_PROXIES = {a.strip() for a in os.environ.get('OGM_TRUSTED_PROXIES', '').split(',') if a.strip()}
BRAND = pages.BRAND                    # what iD calls the map instead of OpenStreetMap
# Each request takes a database connection from the pool (osmdb.PG) and gives
# it back when it is answered, so requests run side by side. LOCK used to put
# every request in one queue and is kept only as an empty block; WRITE keeps
# this process's uploads one at a time (api.last_dirty belongs to the upload
# running), and osmdb.PG.write() those of every process.
LOCK = contextlib.nullcontext()
WRITE = threading.Lock()
DB = None
MAP = None                             # tiles.Tiles: the vector tiles of the map
EXPORT_DIR = None                      # osm/export.py --gzip: the nightly downloads
SESSION_COOKIE, FORM_COOKIE = 'ogm_session', 'ogm_form'
_locales = {}
_failed_logins = {}                    # address -> [timestamps]
_mail_requests = {}                    # address -> [timestamps] of mails asked for


def branded_locale(path):
    """An iD locale file with the map's own name in place of OpenStreetMap.
    Only display text changes: links (wiki.openstreetmap.org and the like)
    keep pointing where they did."""
    if path not in _locales:
        text = open(path, encoding='utf-8').read()
        text = re.sub(r'(?<![/_:=#\w])OpenStreetMap(?![_/])', BRAND, text)
        text = re.sub(r'(?<![/.\w])openstreetmap\.org(?![/\w])', BRAND, text)
        _locales[path] = text.encode('utf-8')
    return _locales[path]


# crawlers read the pages about the project, not the millions of element,
# changeset and user pages, the API or the tiles (the data is in /db/)
ROBOTS = """User-agent: *
Disallow: /api/
Disallow: /node/
Disallow: /way/
Disallow: /relation/
Disallow: /changeset/
Disallow: /user/
Disallow: /history
Disallow: /edit
Disallow: /review/
Disallow: /vt/
Disallow: /tiles/
Disallow: /dem/
Disallow: /oauth2/
Disallow: /login
Disallow: /signup
Disallow: /forgot
"""


CAPABILITIES = {
    'version': '0.6', 'generator': BRAND,
    'api': {'version': {'minimum': '0.6', 'maximum': '0.6'}, 'area': {'maximum': 1.0}, 'note_area': {'maximum': 25},
            'tracepoints': {'per_page': 5000}, 'waynodes': {'maximum': 100000}, 'relationmembers': {'maximum': 32000},
            'changesets': {'maximum_elements': 1000000, 'default_query_limit': 100, 'maximum_query_limit': 100},
            'notes': {'default_query_limit': 100, 'maximum_query_limit': 10000}, 'timeout': {'seconds': 300},
            'status': {'database': 'online', 'api': 'online', 'gpx': 'offline'}},
    'policy': {'imagery': {'blacklist': []}}}


class Server(ThreadingHTTPServer):
    # a browser opens many connections at once (map tiles, vector tiles, heights,
    # the API), more so behind a proxy; the default backlog of 5 turned the
    # surplus away, which iD and MapLibre saw as failed requests
    request_queue_size = 256
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        if os.environ.get('VERBOSE'): super().log_message(fmt, *args)

    # ---------- plumbing ----------

    def handle_one_request(self):
        try: super().handle_one_request()
        finally:
            if DB: DB.release()

    def send(self, code, body, ctype='application/json; charset=utf-8', headers=None):
        if DB: DB.release()            # the answer is ready: the connection can serve others while it is sent
        if isinstance(body, (dict, list)): body = json.dumps(body)
        if isinstance(body, str): body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        cacheable = self.path.startswith(('/tiles/', '/dem/', '/id/', '/leaflet/', '/maplibre/', '/polygon-clipping.js', '/aes.js'))
        if self.path.startswith('/vt/') and code == 200:
            self.send_header('Cache-Control', 'public, max-age=60')      # edits show within a minute
        else:
            self.send_header('Cache-Control', 'max-age=3600' if cacheable and code == 200 else 'no-store')
        if ctype.startswith('text/html'):
            self.send_header('X-Frame-Options', 'SAMEORIGIN')
            self.send_header('X-Content-Type-Options', 'nosniff')
        for k, v in (headers or {}).items():
            for v_ in (v if isinstance(v, list) else [v]): self.send_header(k, v_)
        self.end_headers()
        if self.command != 'HEAD': self.wfile.write(body)

    def html(self, page, code=200, cookies=None):
        self.send(code, page, 'text/html; charset=utf-8', {'Set-Cookie': cookies} if cookies else None)

    def redirect(self, to, cookies=None):
        h = {'Location': to}
        if cookies: h['Set-Cookie'] = cookies
        self.send(303 if self.command == 'POST' else 302, b'', 'text/plain', h)

    def file(self, path):
        if not os.path.isfile(path): return self.send(404, 'not found', 'text/plain')
        ctype = mimetypes.guess_type(path)[0] or 'application/octet-stream'
        if ctype.startswith('text/') or ctype in ('application/javascript', 'application/json'): ctype += '; charset=utf-8'
        self.send(200, open(path, 'rb').read(), ctype)

    def export_file(self, rel):
        """A file of the database export (osm/db_export.py), or a folder's index.html."""
        f = self.under(EXPORT_DIR, rel) if rel else os.path.realpath(EXPORT_DIR)
        if f and os.path.isdir(f): f = os.path.join(f, 'index.html')
        if not f or not os.path.isfile(f) or os.path.basename(f).endswith('.part'): return self.send(404, 'not found', 'text/plain')
        name = os.path.basename(f)
        ctype = ('application/gzip' if name.endswith('.gz') else 'text/html; charset=utf-8' if name.endswith('.html')
                 else 'application/json; charset=utf-8' if name.endswith('.json') else 'text/plain; charset=utf-8')
        h = {'Cache-Control': 'public, max-age=600', 'Access-Control-Allow-Origin': '*'}
        if name.endswith('.gz'): h['Content-Disposition'] = f'attachment; filename="{name}"'
        self.send(200, open(f, 'rb').read(), ctype, h)

    def under(self, base, rel):
        """A file inside base, never outside it."""
        f = os.path.realpath(os.path.join(base, rel.lstrip('/')))
        return f if f.startswith(os.path.realpath(base) + os.sep) else None

    def body(self):
        n = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(n) if n else b''
        if 'gzip' in (self.headers.get('Content-Encoding') or '') or raw[:2] == b'\x1f\x8b':
            import gzip; raw = gzip.decompress(raw)          # iD compresses its uploads
        return raw.decode('utf-8')

    def form(self):
        return {k: v[0] for k, v in urllib.parse.parse_qs(self.body(), keep_blank_values=True).items()}

    def behind_proxy(self):
        return self.client_address[0] in TRUSTED_PROXIES

    def remote_addr(self):
        """The visitor's address: behind the trusted proxy (and Cloudflare in
        front of it) from their headers, otherwise the connection's own."""
        if self.behind_proxy():
            a = self.headers.get('CF-Connecting-IP') or (self.headers.get('X-Forwarded-For') or '').split(',')[0].strip()
            if a: return a
        return self.client_address[0]

    def https(self):
        return self.behind_proxy() and (self.headers.get('X-Forwarded-Proto') or '').lower() == 'https'

    def set_cookie(self, name, value, max_age=None):
        c = f'{name}={value}; Path=/; HttpOnly; SameSite=Lax'
        if max_age is not None: c += f'; Max-Age={max_age}'
        if self.https(): c += '; Secure'
        return c

    def host(self):
        return (self.headers.get('Host') or '').split(':')[0].lower()

    def cookie(self, name):
        c = SimpleCookie(self.headers.get('Cookie') or '')
        return c[name].value if name in c else None

    def base_url(self):
        """Where links in mails point: the canonical host, or (in local
        development) the host this request came to."""
        if CANONICAL_HOST: return 'https://' + CANONICAL_HOST
        return ('https' if self.https() else 'http') + '://' + (self.headers.get('Host') or 'localhost')

    def mail_allowed(self, per_hour=5):
        """At most per_hour mails asked for from one address, so the forms
        cannot be used to flood someone's inbox (or the gateway)."""
        addr = self.remote_addr()
        recent = [t for t in _mail_requests.get(addr, []) if t > time.time() - 3600]
        _mail_requests[addr] = recent
        if len(recent) >= per_hour: return False
        recent.append(time.time())
        return True

    def send_confirmation(self, u, email):
        """Mails u a link that confirms email as the account's address."""
        with LOCK: tok = auth.new_email_token(DB, u['id'], email)
        mail.send(email, 'Confirm your e-mail address for OpenGTAMap',
                  mail.confirm_text(u['display_name'], f'{self.base_url()}/verify/{tok}', bool(u.get('email_verified'))))

    def session(self):
        """(user, csrf, session token) of the browser, or (None, None, None)."""
        tok = self.cookie(SESSION_COOKIE)
        with LOCK: u, csrf = auth.session(DB, tok)
        return (u, csrf, tok) if u else (None, None, None)

    def form_csrf(self):
        """A CSRF token for the login and sign-up forms (no session yet): kept
        in a cookie and repeated in the form."""
        tok = self.cookie(FORM_COOKIE)
        if tok and re.fullmatch(r'[\w-]{20,}', tok): return tok, None
        import secrets
        tok = secrets.token_urlsafe(24)
        return tok, self.set_cookie(FORM_COOKIE, tok)

    def api_user(self):
        """The user of an API request: by its OAuth 2 token only, never by the
        site's session cookie, so no other web page can edit in a visitor's name."""
        h = self.headers.get('Authorization') or ''
        if h.startswith('Bearer '):
            with LOCK: return auth.token_user(DB, h[7:].strip())
        return None

    def unauthorized(self):
        return self.send(401, "Couldn't authenticate you", 'text/plain', {'WWW-Authenticate': 'Bearer realm="OpenGTAMap"'})

    def unconfirmed(self):
        return self.send(403, f'Confirm your e-mail address first: {self.base_url()}/confirm', 'text/plain')

    def do_HEAD(self): self.do_GET()
    def do_OPTIONS(self): self.send(204, b'')

    # ---------- GET ----------

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); p = u.path; q = urllib.parse.parse_qs(u.query)
        try:
            if p == '/healthz': return self.send(200, 'ok', 'text/plain')
            if p == '/robots.txt': return self.send(200, ROBOTS, 'text/plain; charset=utf-8')
            # one site, one host: www. goes to the main host, editor. to /edit there
            # (a login cookie belongs to a single host)
            h = self.host()
            if CANONICAL_HOST and h == 'www.' + CANONICAL_HOST:
                return self.send(301, b'', 'text/plain', {'Location': f'https://{CANONICAL_HOST}{self.path}'})
            if CANONICAL_HOST and EDITOR_HOST and h == EDITOR_HOST:
                return self.send(301, b'', 'text/plain', {'Location': f'https://{CANONICAL_HOST}/edit'})
            if p.startswith('/api/'): return self.api_get(p, q)
            if p == '/review/count':
                with LOCK: return self.send(200, api.review_count())
            if p == '/review/progress':
                with LOCK: return self.send(200, api.review_progress())
            if p == '/review/next':
                try: lat, lon = float(q['lat'][0]), float(q['lon'][0])
                except (KeyError, ValueError): return self.send(400, 'lat and lon are required', 'text/plain')
                exclude = [x for x in q.get('exclude', [''])[0].split(',') if re.fullmatch(r'[wr]\d+', x)][:2000]
                order = 'doubt' if q.get('order', [''])[0] == 'doubt' else 'near'
                with LOCK: found = api.review_next(lat, lon, exclude, order); left = api.review_count()['total']
                return self.send(200, {'next': found, 'total': left})
            if p == '/review/sure':
                try: box = [float(v) for v in q['bbox'][0].split(',')]
                except (KeyError, ValueError): return self.send(400, 'bbox=minlon,minlat,maxlon,maxlat is required', 'text/plain')
                if len(box) != 4 or box[2] - box[0] > 0.05 or box[3] - box[1] > 0.05:
                    return self.send(400, 'bbox: four numbers, at most 0.05 degrees across', 'text/plain')
                with LOCK: return self.send(200, {'sure': api.review_sure(*box), 'min': api.SURE})
            if p.startswith('/vt/'):
                m = re.fullmatch(r'/vt/(\d+)/(\d+)/(\d+)\.pbf', p)
                data = MAP.get(*map(int, m.groups())) if m else None
                if data is None: return self.send(404, 'no tile', 'text/plain')
                return self.send(200, data, 'application/vnd.mapbox-vector-tile')
            if p in ('/download/leonida.osm.gz', '/download/leonida.geojson.gz'):     # the first layout's links
                return self.send(301, b'', 'text/plain', {'Location': '/db/latest/' + p.rsplit('/', 1)[1]})
            if p == '/db': return self.send(301, b'', 'text/plain', {'Location': '/db/'})
            if p.startswith('/db/'):
                return self.export_file(p[len('/db/'):])
            if p.startswith('/dem/'):
                m = re.fullmatch(r'/dem/(\d+)/(\d+)/(\d+)\.png', p)
                f = m and os.path.join(MAP.terrain_dir, 'dem', *m.groups()[:2], m.group(3) + '.png')
                return self.file(f) if f and os.path.isfile(f) else self.send(204, b'', 'image/png')
            if p.startswith('/fonts/'):                    # MapLibre's glyph ranges (osm/fetch_id.sh)
                f = self.under(os.path.join(VENDOR, 'fonts'), urllib.parse.unquote(p[len('/fonts/'):]))
                if not f or not os.path.isfile(f): return self.send(404, 'no such glyphs', 'text/plain')
                return self.send(200, open(f, 'rb').read(), 'application/x-protobuf', {'Cache-Control': 'public, max-age=2592000'})
            if p.startswith('/maplibre/'):
                f = self.under(MAPLIBRE, p[len('/maplibre/'):])
                return self.file(f) if f else self.send(404, 'not found', 'text/plain')
            if p.startswith('/tiles/'):
                m = re.fullmatch(r'/tiles/(\d+)/(\d+)/(\d+)\.jpg', p)
                return self.tile(*map(int, m.groups())) if m else self.send(404, 'not found', 'text/plain')
            if p in ('/favicon.ico', '/favicon.svg', '/apple-touch-icon.png', '/icon-192.png', '/icon-512.png'):
                ctype = {'ico': 'image/x-icon', 'svg': 'image/svg+xml', 'png': 'image/png'}[p.rsplit('.', 1)[1]]
                return self.send(200, open(os.path.join(HERE, 'icons', p[1:]), 'rb').read(), ctype, {'Cache-Control': 'public, max-age=604800'})
            if p in ('/site.css', '/site.js', '/editor.js', '/editor.css', '/subtle-shim.js'): return self.file(os.path.join(HERE, p[1:]))
            if p == '/aes.js': return self.file(AESJS)
            if p == '/polygon-clipping.js': return self.file(POLYCLIP)
            if p.startswith('/leaflet/'):
                f = self.under(LEAFLET, p[len('/leaflet/'):])
                return self.file(f) if f else self.send(404, 'not found', 'text/plain')
            if p == '/land.html': return self.file(os.path.join(ID_DIST, 'land.html'))
            if p.startswith('/id/'):
                f = self.under(ID_DIST, p[4:])
                if not f or not os.path.isfile(f): return self.send(404, 'not found', 'text/plain')
                if p.startswith('/id/locales/') and p.endswith('.json'):
                    return self.send(200, branded_locale(f), 'application/json; charset=utf-8')
                return self.file(f)
            if p == '/oauth2/authorize': return self.authorize(q)
            return self.page_get(p, q)
        except Exception as e:
            import traceback; traceback.print_exc()
            return self.send(500, 'Internal server error', 'text/plain')     # the details go to the log only

    def page_get(self, p, q):
        user, csrf, stok = self.session()
        arg = lambda k, d=None: q.get(k, [d])[0]
        if p in ('/', '/index.html'):
            with LOCK:
                recent = [api.changeset_json(r) for r in api.rows('SELECT * FROM changesets ORDER BY id DESC LIMIT 15')]
                progress = api.review_progress()
            return self.html(pages.home(user, csrf, recent, progress))
        if p == '/edit':
            if not user: return self.redirect('/login?next=' + urllib.parse.quote('/edit'))
            if not auth.can_edit(user): return self.redirect('/confirm')
            with LOCK: tok = auth.session_token(DB, stok, user['id'])
            return self.html(pages.edit_page(user, csrf, tok))
        if p == '/login':
            if user: return self.redirect(safe_next(arg('next')) or '/')
            tok, cookie = self.form_csrf()
            return self.html(pages.login_page(tok, next_=safe_next(arg('next')) or ''), cookies=cookie)
        if p == '/signup':
            if user: return self.redirect('/')
            tok, cookie = self.form_csrf()
            return self.html(pages.signup_page(tok), cookies=cookie)
        if p == '/forgot':
            if user: return self.redirect('/account')
            tok, cookie = self.form_csrf()
            return self.html(pages.forgot_page(tok), cookies=cookie)
        if p == '/confirm':
            if not user: return self.redirect('/login?next=/confirm')
            with LOCK: pending = auth.pending_email(DB, user['id'])
            return self.html(pages.confirm_page(user, csrf, pending))
        m = re.fullmatch(r'/verify/([\w-]{20,})', p)
        if m:
            with LOCK: who, old, err = auth.use_email_token(DB, m.group(1))
            if err: return self.html(pages.error_page(user, csrf, 404, err), 404)
            if old and old.lower() != who['email'].lower():
                mail.send(old, 'Your OpenGTAMap e-mail address was changed',
                          mail.notice_text(who['display_name'], f'The e-mail address of your OpenGTAMap account is now {mail.masked(who["email"])}. '
                                           'Mail about the account goes there from now on.'))
            print(f'{osmdb.now()} {who["display_name"]} confirmed an e-mail address', flush=True)
            return self.html(pages.verified_page(user, csrf, who))
        m = re.fullmatch(r'/reset/([\w-]{20,})', p)
        if m:
            with LOCK: who = auth.reset_user(DB, m.group(1))
            if not who: return self.html(pages.error_page(user, csrf, 404, 'This link has expired or was already used.'), 404)
            tok, cookie = self.form_csrf()
            return self.html(pages.reset_page(tok, who), cookies=cookie)
        if p == '/account':
            if not user: return self.redirect('/login?next=/account')
            with LOCK: pending = auth.pending_email(DB, user['id'])
            return self.html(pages.account_page(user, csrf, pending=pending))
        if p == '/history':
            before = arg('before')
            with LOCK:
                if before and before.isdigit():
                    rs = api.rows('SELECT * FROM changesets WHERE id < ? ORDER BY id DESC LIMIT 50', (int(before),))
                else:
                    rs = api.rows('SELECT * FROM changesets ORDER BY id DESC LIMIT 50')
                items = [api.changeset_json(r) for r in rs]
            return self.html(pages.history_page(user, csrf, items, items[-1]['id'] if len(items) == 50 else None))
        if p == '/copyright': return self.html(pages.copyright_page(user, csrf))
        if p == '/contact': return self.html(pages.contact_page(user, csrf))
        if p == '/imprint': return self.html(pages.imprint_page(user, csrf))
        if p in ('/impressum', '/legal'): return self.redirect('/imprint')
        if p == '/privacy': return self.html(pages.privacy_page(user, csrf))
        if p == '/datenschutz': return self.redirect('/privacy')
        m = re.fullmatch(r'/changeset/(\d+)', p)
        if m:
            page = max(0, int(arg('page', '0') or 0)); per = 200
            with LOCK:
                r = api.changeset_row(int(m.group(1)))
                if not r: return self.html(pages.error_page(user, csrf, 404, 'No such changeset.'), 404)
                c = api.changeset_json(r)
                contents = api.changeset_contents(r['id'], per, page * per)
            return self.html(pages.changeset_page(user, csrf, c, contents, page, per))
        m = re.fullmatch(r'/(node|way|relation)/(\d+)(?:/history)?', p)
        if m:
            kind, i = m.group(1), int(m.group(2))
            with LOCK:
                versions = api.history(kind, i)
                if not versions: return self.html(pages.error_page(user, csrf, 404, f'No such {kind}.'), 404)
                par = api.parents(kind, i)
                geom = api.geometry(kind, i)
            return self.html(pages.element_page(user, csrf, kind, i, versions, par, geom))
        m = re.fullmatch(r'/user/([^/]+)', p)
        if m:
            name = urllib.parse.unquote(m.group(1)); before = arg('before')
            with LOCK:
                who = auth.user_by(DB, display_name=name)
                if not who: return self.html(pages.error_page(user, csrf, 404, 'No such user.'), 404)
                if before and before.isdigit():
                    rs = api.rows('SELECT * FROM changesets WHERE user_id = ? AND id < ? ORDER BY id DESC LIMIT 50', (who['id'], int(before)))
                else:
                    rs = api.rows('SELECT * FROM changesets WHERE user_id = ? ORDER BY id DESC LIMIT 50', (who['id'],))
                items = [api.changeset_json(r) for r in rs]
                n, ch = DB.execute('SELECT COUNT(*), COALESCE(SUM(num_changes), 0) FROM changesets WHERE user_id = ?', (who['id'],)).fetchone()
            return self.html(pages.user_page(user, csrf, who, items, items[-1]['id'] if len(items) == 50 else None, {'changesets': n, 'changes': ch}))
        return self.html(pages.error_page(user, csrf, 404, 'Nothing here.'), 404)

    def authorize(self, q):
        """OAuth 2 authorisation for editors (iD, JOSM): a logged-in user is
        sent straight back with a code; anyone else logs in first."""
        user, _, _ = self.session()
        arg = lambda k: q.get(k, [''])[0]
        if arg('response_type') != 'code' or not arg('redirect_uri'):
            return self.html(pages.authorize_error('This login link is incomplete.'), 400)
        if not user:
            return self.redirect('/login?next=' + urllib.parse.quote(self.path))
        if not auth.can_edit(user): return self.redirect('/confirm')
        with LOCK:
            code = auth.new_code(DB, user['id'], arg('client_id'), arg('redirect_uri'), arg('code_challenge'),
                                 arg('code_challenge_method') or 'plain', arg('scope'))
        ru = arg('redirect_uri')
        return self.redirect(ru + ('&' if '?' in ru else '?') + urllib.parse.urlencode({'code': code, 'state': arg('state')}))

    # ---------- POST ----------

    def do_POST(self):
        u = urllib.parse.urlparse(self.path); p = u.path
        try:
            if p.startswith('/api/'): return self.api_post(p)
            if p == '/oauth2/token':
                f = self.form()
                f.update({k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()})
                if f.get('grant_type') != 'authorization_code':
                    return self.send(400, {'error': 'unsupported_grant_type'})
                with LOCK: tok = auth.redeem_code(DB, f.get('code', ''), f.get('redirect_uri'), f.get('code_verifier'))
                if not tok: return self.send(400, {'error': 'invalid_grant'})
                return self.send(200, {'access_token': tok, 'token_type': 'Bearer', 'scope': 'read_prefs write_api', 'created_at': int(time.time())})
            if p == '/oauth2/revoke':
                f = self.form()
                with LOCK: auth.revoke_token(DB, f.get('token', ''))
                return self.send(200, {})
            return self.page_post(p)
        except Exception as e:
            import traceback; traceback.print_exc()
            return self.send(500, 'Internal server error', 'text/plain')     # the details go to the log only

    def page_post(self, p):
        f = self.form()
        user, csrf, stok = self.session()
        if p in ('/login', '/signup'):
            tok = self.cookie(FORM_COOKIE)
            if not tok or f.get('csrf') != tok:
                return self.html(pages.error_page(None, '', 400, 'This form has expired. Please go back and try again.'), 400)
            if p == '/login':
                addr = self.remote_addr()
                recent = [t for t in _failed_logins.get(addr, []) if t > time.time() - 600]
                if len(recent) >= 10:
                    return self.html(pages.login_page(tok, 'Too many attempts. Try again in a few minutes.', f.get('name', '')), 429)
                with LOCK: who, err = auth.login(DB, f.get('name', '').strip(), f.get('password', ''))
                if err:
                    _failed_logins[addr] = recent + [time.time()]
                    return self.html(pages.login_page(tok, err, f.get('name', ''), safe_next(f.get('next')) or ''), 403)
            else:
                if f.get('password') != f.get('password2'):
                    return self.html(pages.signup_page(tok, 'The two passwords differ.', f), 400)
                if not f.get('terms'):
                    return self.html(pages.signup_page(tok, 'Please agree to the terms.', f), 400)
                if not self.mail_allowed():
                    return self.html(pages.signup_page(tok, 'Too many sign-ups from your network. Try again in an hour.', f), 429)
                with LOCK: who, err = auth.register(DB, f.get('name', ''), f.get('email', ''), f.get('password', ''))
                if err: return self.html(pages.signup_page(tok, err, f), 400)
                print(f'{osmdb.now()} new user {who["display_name"]}', flush=True)
                self.send_confirmation(who, who['email'])
            with LOCK: sess = auth.new_session(DB, who['id'])
            cookie = self.set_cookie(SESSION_COOKIE, sess, auth.SESSION_DAYS * 86400)
            if p == '/signup': return self.redirect('/confirm', cookies=cookie)
            return self.redirect(safe_next(f.get('next')) or '/', cookies=cookie)
        if p == '/forgot':
            tok = self.cookie(FORM_COOKIE)
            if not tok or f.get('csrf') != tok:
                return self.html(pages.error_page(None, '', 400, 'This form has expired. Please go back and try again.'), 400)
            name = f.get('name', '').strip()
            if not name: return self.html(pages.forgot_page(tok, 'Enter your display name or e-mail address.'), 400)
            if not self.mail_allowed():
                return self.html(pages.forgot_page(tok, 'Too many requests. Try again in an hour.'), 429)
            with LOCK:
                who = auth.user_by(DB, email=name) if '@' in name else auth.user_by(DB, display_name=name)
                link = None
                # the same answer whether the account exists or not, and one mail per 10 minutes at most
                if (who and who['email'] and who['status'] == 'active' and who['role'] != 'system'
                        and not auth.recent_reset(DB, who['id'], 600)):
                    link = f'{self.base_url()}/reset/{auth.new_reset(DB, who["id"], auth.RESET_HOURS, who["email"])}'
            if link: mail.send(who['email'], 'Reset your OpenGTAMap password', mail.reset_text(who['display_name'], link))
            return self.html(pages.forgot_page(tok, sent=True))
        m = re.fullmatch(r'/reset/([\w-]{20,})', p)
        if m:
            tok = self.cookie(FORM_COOKIE)
            if not tok or f.get('csrf') != tok:
                return self.html(pages.error_page(None, '', 400, 'This form has expired. Please go back and try again.'), 400)
            with LOCK: who = auth.reset_user(DB, m.group(1))
            if not who: return self.html(pages.error_page(None, '', 404, 'This link has expired or was already used.'), 404)
            if f.get('password') != f.get('password2'):
                return self.html(pages.reset_page(tok, who, 'The two passwords differ.'), 400)
            email = f.get('email', '').strip()
            with LOCK:
                if email:
                    other = auth.user_by(DB, email=email)
                    if not auth.EMAIL_RE.match(email) or (other and other['id'] != who['id']):
                        return self.html(pages.reset_page(tok, who, 'That email address cannot be used.'), 400)
                who, err = auth.use_reset(DB, m.group(1), f.get('password', ''))
                if err: return self.html(pages.reset_page(tok, auth.reset_user(DB, m.group(1)) or {'display_name': '', 'email': ''}, err), 400)
                sess = auth.new_session(DB, who['id'])
            cookie = self.set_cookie(SESSION_COOKIE, sess, auth.SESSION_DAYS * 86400)
            # a new address counts once its owner opens the link mailed to it
            if email and email.lower() != (who['email'] or '').lower():
                self.send_confirmation(who, email)
                return self.redirect('/confirm', cookies=cookie)
            if not auth.can_edit(who): return self.redirect('/confirm', cookies=cookie)
            return self.redirect('/', cookies=cookie)
        # everything else needs a session and its CSRF token
        if not user: return self.redirect('/login')
        if f.get('csrf') != csrf:
            return self.html(pages.error_page(user, csrf, 400, 'This form has expired. Please go back and try again.'), 400)
        if p == '/logout':
            with LOCK: auth.end_session(DB, stok)
            return self.redirect('/', cookies=self.set_cookie(SESSION_COOKIE, '', 0))
        if p == '/confirm':
            with LOCK: to = auth.pending_email(DB, user['id']) or (None if user['email_verified'] else user['email'])
            if not to: return self.redirect('/confirm')
            with LOCK: recent = auth.recent_email_token(DB, user['id'], 300)
            if recent or not self.mail_allowed():
                return self.html(pages.confirm_page(user, csrf, to, error='A link was sent a few minutes ago. Please wait for it, '
                                                    'and look in your spam folder too.'), 429)
            self.send_confirmation(user, to)
            return self.html(pages.confirm_page(user, csrf, to, message='Sent. The link works for 48 hours.'))
        if p == '/account':
            msg = err = ''
            notice = None
            email = f.get('email', '').strip()
            if email and email.lower() == (user['email'] or '').lower(): email = ''
            with LOCK:
                DB.execute('UPDATE users SET description = ? WHERE id = ?', (f.get('description', '')[:2000], user['id']))
                if email:
                    other = auth.user_by(DB, email=email)
                    if not auth.check_password(f.get('old', ''), user['pass_hash'] or ''): err = 'Enter your current password to change the e-mail address.'
                    elif not auth.EMAIL_RE.match(email) or (other and other['id'] != user['id']): err = 'That e-mail address cannot be used.'
                    elif auth.recent_email_token(DB, user['id'], 300) or not self.mail_allowed(): err = 'A link was sent a few minutes ago. Please wait a little.'
                if f.get('new') and not err:
                    if not auth.check_password(f.get('old', ''), user['pass_hash'] or ''): err = 'The current password is wrong.'
                    elif len(f['new']) < 8: err = 'Choose a new password of at least 8 characters.'
                    else:
                        DB.execute('UPDATE users SET pass_hash = ? WHERE id = ?', (auth.hash_password(f['new']), user['id']))
                        # every other browser and editor has to log in again
                        DB.execute('DELETE FROM sessions WHERE user_id = ? AND token != ?', (user['id'], stok))
                        DB.execute('DELETE FROM access_tokens WHERE user_id = ? AND (session IS NULL OR session != ?)', (user['id'], stok))
                        msg = 'Password changed.'
                        if user['email'] and user['email_verified']:
                            notice = 'The password of your OpenGTAMap account was changed, and every other browser and editor was logged out.'
                msg = msg or ('Saved.' if not err else '')
                user = auth.user_by(DB, id=user['id'])
            if notice: mail.send(user['email'], 'Your OpenGTAMap password was changed', mail.notice_text(user['display_name'], notice))
            if email and not err:
                self.send_confirmation(user, email)
                msg = (msg + ' ' if msg != 'Saved.' else '') + f'We sent a link to {email}. Your address changes once you open it.'
            with LOCK: pending = auth.pending_email(DB, user['id'])
            return self.html(pages.account_page(user, csrf, msg, err, pending), 400 if err else 200)
        m = re.fullmatch(r'/user/([^/]+)/(suspend|unsuspend)', p)
        if m and user['role'] == 'admin':
            with LOCK:
                who = auth.user_by(DB, display_name=urllib.parse.unquote(m.group(1)))
                if who and who['role'] != 'system' and who['id'] != user['id']:
                    DB.execute('UPDATE users SET status = ? WHERE id = ?', ('suspended' if m.group(2) == 'suspend' else 'active', who['id']))
                    if m.group(2) == 'suspend':
                        DB.execute('DELETE FROM sessions WHERE user_id = ?', (who['id'],))
                        DB.execute('DELETE FROM access_tokens WHERE user_id = ?', (who['id'],))
            return self.redirect('/user/' + m.group(1))
        return self.html(pages.error_page(user, csrf, 404, 'Nothing here.'), 404)

    # ---------- API ----------

    def api_get(self, p, q):
        arg = lambda k, d='': q.get(k, [d])[0]
        if p in ('/api/capabilities', '/api/capabilities.json', '/api/0.6/capabilities', '/api/0.6/capabilities.json'):
            return self.send(200, CAPABILITIES)
        if p in ('/api/0.6/user/details', '/api/0.6/user/details.json'):
            u = self.api_user()
            if not u: return self.unauthorized()
            with LOCK: return self.send(200, {'version': '0.6', 'user': api.user_json(u, private=True)})
        m = re.fullmatch(r'/api/0\.6/user/(\d+)(\.json)?', p)
        if m:
            with LOCK:
                u = auth.user_by(DB, id=int(m.group(1)))
                if not u: return self.send(404, 'not found', 'text/plain')
                return self.send(200, {'version': '0.6', 'user': api.user_json(u)})
        if p in ('/api/0.6/users', '/api/0.6/users.json'):
            ids = [int(v) for v in arg('users').split(',') if v.strip().isdigit()]
            with LOCK:
                us = [auth.user_by(DB, id=i) for i in ids]
                return self.send(200, {'version': '0.6', 'users': [{'user': api.user_json(u)} for u in us if u]})
        if p in ('/api/0.6/changesets', '/api/0.6/changesets.json'):
            sql, args = 'SELECT * FROM changesets', []
            if arg('user').isdigit(): sql += ' WHERE user_id = ?'; args.append(int(arg('user')))
            elif arg('display_name'):
                with LOCK: who = auth.user_by(DB, display_name=arg('display_name'))
                sql += ' WHERE user_id = ?'; args.append(who['id'] if who else -1)
            with LOCK:
                cs = [api.changeset_json(r) for r in api.rows(sql + ' ORDER BY id DESC LIMIT 100', args)]
            return self.send(200, {'version': '0.6', 'changesets': cs})
        m = re.fullmatch(r'/api/0\.6/changeset/(\d+)(\.json)?', p)
        if m:
            with LOCK:
                r = api.changeset_row(int(m.group(1)))
                if not r: return self.send(404, 'not found', 'text/plain')
                return self.send(200, {'version': '0.6', 'changeset': api.changeset_json(r)})
        if p.startswith('/api/0.6/notes'):
            return self.send(200, {'type': 'FeatureCollection', 'features': []})
        if p in ('/api/0.6/map', '/api/0.6/map.json'):
            try:
                b = [float(v) for v in arg('bbox').split(',')]
                assert len(b) == 4 and b[0] < b[2] and b[1] < b[3]
            except (ValueError, AssertionError):
                return self.send(400, 'The parameter bbox is required and must be min_lon,min_lat,max_lon,max_lat', 'text/plain')
            if (b[2] - b[0]) * (b[3] - b[1]) > CAPABILITIES['api']['area']['maximum']:
                return self.send(400, 'The area is too large', 'text/plain')
            els = api.map_bbox_json(*b)
            return self.send(200, '{"version": "0.6", "generator": ' + json.dumps(BRAND) + ', "elements": ' + els + '}')
        m = re.fullmatch(r'/api/0\.6/(nodes|ways|relations)(\.json)?', p)
        if m:
            kind = m.group(1)[:-1]
            ids = [int(re.match(r'\d+', v).group()) for v in arg(m.group(1)).split(',') if re.match(r'\d+', v)]
            with LOCK: els = api.current(kind, ids)
            return self.send(200, {'version': '0.6', 'elements': els})
        m = re.fullmatch(r'/api/0\.6/(node|way|relation)/(\d+)(?:/(full|relations|ways|history|\d+))?(\.json)?', p)
        if m:
            kind, i, sub = m.group(1), int(m.group(2)), m.group(3)
            with LOCK:
                if sub == 'history':
                    els = api.history(kind, i)
                    if not els: return self.send(404, 'not found', 'text/plain')
                    return self.send(200, {'version': '0.6', 'elements': els})
                if sub and sub.isdigit():
                    e = api.version(kind, i, int(sub))
                    if not e: return self.send(404, 'not found', 'text/plain')
                    return self.send(200, {'version': '0.6', 'elements': [e]})
                if sub in ('relations', 'ways'):
                    ids = [pid for k, pid in api.parents(kind, i) if k == sub[:-1]]
                    return self.send(200, {'version': '0.6', 'elements': api.current(sub[:-1], ids)})
                els = api.full(kind, i) if sub == 'full' and kind != 'node' else api.current(kind, [i])
            if not els: return self.send(404, 'not found', 'text/plain')
            if els[-1].get('visible') is False: return self.send(410, 'gone', 'text/plain')
            return self.send(200, {'version': '0.6', 'elements': els})
        return self.send(404, 'not found', 'text/plain')

    def api_post(self, p):
        m = re.fullmatch(r'/api/0\.6/changeset/(\d+)/upload', p)
        if not m: return self.send(404, 'not found', 'text/plain')
        u = self.api_user()
        if not u: return self.unauthorized()
        if not auth.can_edit(u): return self.unconfirmed()
        cs = int(m.group(1)); text = self.body()
        with WRITE:
            try:
                with DB.write():
                    row = DB.execute('SELECT closed, user_id FROM changesets WHERE id = ?', (cs,)).fetchone()
                    if not row: raise api.Conflict(404, 'Changeset not found')
                    if row[1] != u['id']: raise api.Conflict(409, "The user doesn't own that changeset")
                    if row[0]: raise api.Conflict(409, f'The changeset {cs} was closed at {row[0]}')
                    diff = api.upload(cs, text)
                dirty = list(api.last_dirty)
            except api.Conflict as c:
                return self.send(c.code, str(c), 'text/plain')
            except ET.ParseError as e:
                return self.send(400, f'Cannot parse the upload: {e}', 'text/plain')
        n = MAP.invalidate(dirty)
        print(f'{osmdb.now()} {u["display_name"]} saved changeset {cs} ({n} map tiles to redraw)', flush=True)
        return self.send(200, diff, 'text/xml; charset=utf-8')

    def do_PUT(self):
        p = urllib.parse.urlparse(self.path).path
        try:
            u = self.api_user()
            if not u: return self.unauthorized()
            text = self.body()
            tags = {}
            if text.strip():
                try: tags = {t.get('k'): t.get('v') for t in ET.fromstring(text).iter('tag')}
                except ET.ParseError as e: return self.send(400, f'Cannot parse: {e}', 'text/plain')
            if p == '/api/0.6/changeset/create':
                if not auth.can_edit(u): return self.unconfirmed()
                with LOCK:
                    cs = DB.execute('INSERT INTO changesets (tags, created, user_id) VALUES (?, ?, ?) RETURNING id',
                                    (json.dumps(tags), osmdb.now(), u['id'])).fetchone()[0]
                return self.send(200, str(cs), 'text/plain; charset=utf-8')
            m = re.fullmatch(r'/api/0\.6/changeset/(\d+)(/close)?', p)
            if m:
                cs = int(m.group(1))
                with LOCK:
                    row = DB.execute('SELECT closed, user_id FROM changesets WHERE id = ?', (cs,)).fetchone()
                    if not row: return self.send(404, 'Changeset not found', 'text/plain')
                    if row[1] != u['id']: return self.send(409, "The user doesn't own that changeset", 'text/plain')
                    if row[0]: return self.send(409, f'The changeset {cs} was closed at {row[0]}', 'text/plain')
                    if m.group(2):
                        DB.execute('UPDATE changesets SET closed = ? WHERE id = ?', (osmdb.now(), cs))
                        closed = api.changeset_json(api.changeset_row(cs))
                    else: closed = None
                if closed:
                    if closed['changes_count']: discord.post_changeset(closed)      # to #map-changes, in the background
                    return self.send(200, b'', 'text/plain')
                with LOCK:
                    DB.execute('UPDATE changesets SET tags = ? WHERE id = ?', (json.dumps(tags), cs))
                    c = api.changeset_json(api.changeset_row(cs))
                doc = ET.Element('osm', version='0.6', generator=BRAND)
                e = ET.SubElement(doc, 'changeset', id=str(cs), user=c['user'], uid=str(c['uid']), created_at=c['created_at'], open='true')
                for k, v in tags.items(): ET.SubElement(e, 'tag', k=k, v=v)
                return self.send(200, ET.tostring(doc, encoding='unicode'), 'text/xml; charset=utf-8')
            return self.send(404, 'not found', 'text/plain')
        except Exception as e:
            import traceback; traceback.print_exc()
            return self.send(500, 'Internal server error', 'text/plain')     # the details go to the log only

    # ---------- tiles ----------

    def tile(self, z, x, y):
        f = f'{TILES}/{z}/{x}/{y}.jpg'
        if os.path.exists(f): return self.file(f)
        if z <= 18 or z > 24: return self.send(404, 'no tile', 'text/plain')
        # beyond the finest level: enlarge the part of the z18 tile it covers
        import cv2
        k = z - 18; px, py = x >> k, y >> k
        src = f'{TILES}/18/{px}/{py}.jpg'
        if not os.path.exists(src): return self.send(404, 'no tile', 'text/plain')
        img = cv2.imread(src); s = 256 >> k
        ox, oy = (x - (px << k)) * s, (y - (py << k)) * s
        part = cv2.resize(img[oy:oy + s, ox:ox + s], (256, 256), interpolation=cv2.INTER_CUBIC)
        ok, buf = cv2.imencode('.jpg', part, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return self.send(200, buf.tobytes(), 'image/jpeg')


def safe_next(n):
    """Only local paths are followed after a login, never another site."""
    if n and n.startswith('/') and not n.startswith('//') and '\\' not in n: return n
    return None


def lan_address():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('10.255.255.255', 1)); a = s.getsockname()[0]; s.close(); return a
    except OSError:
        return '127.0.0.1'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=int(os.environ.get('OGM_PORT', 8800)))
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--db', default=None, help='the PostgreSQL database (default: OGM_DATABASE_URL, or libpq\'s PG* variables)')
    ap.add_argument('--data', default=os.environ.get('OGM_DATA') or HERE,
                    help='the folder with the export, the tile cache, terrain/ and the review scores')
    a = ap.parse_args()
    if not all(os.path.isdir(d) for d in (ID_DIST, LEAFLET, MAPLIBRE)): sys.exit(f'iD, Leaflet or MapLibre not found in {VENDOR}: run osm/fetch_id.sh')
    DB = osmdb.connect(a.db, max_size=int(os.environ.get('OGM_DB_CONNECTIONS', 40)))
    api.DB = DB
    data = os.path.abspath(a.data)
    EXPORT_DIR = os.environ.get('OGM_EXPORT') or os.path.join(data, 'export')
    pages.EXPORT_DIR = EXPORT_DIR
    discord.WEBHOOK_FILE = os.path.join(data, 'discord_webhook.url')
    api.SCORES_PATH = os.environ.get('OGM_REVIEW_SCORES') or os.path.join(data, 'review_score.json')
    MAP = tiles.Tiles(DB, os.environ.get('OGM_VT_CACHE') or os.path.join(data, 'vt-cache'),
                      os.environ.get('OGM_TERRAIN') or os.path.join(data, 'terrain'))
    # render the whole map ahead, so no visitor waits for a cold cache after a
    # deploy or an import (tiles already cached are skipped); in a process of
    # its own at low priority, so the site and the API stay quick meanwhile
    import subprocess
    env = dict(os.environ, OGM_DATABASE_URL=a.db) if a.db else None
    subprocess.Popen([sys.executable, '-I', os.path.join(HERE, 'tiles.py'), 'prewarm', '-', MAP.cache, MAP.terrain_dir],
                     preexec_fn=lambda: os.nice(15), env=env)
    srv = Server((a.host, a.port), Handler)
    print(f'{BRAND}: http://{lan_address()}:{a.port}/  (and http://localhost:{a.port}/)', flush=True)
    srv.serve_forever()
