"""The map itself: vector tiles rendered from the database.

    GET /vt/{z}/{x}/{y}.pbf          Mapbox Vector Tiles, zoom 10 to 16

Layers, in the spirit of OpenMapTiles: land (from the coastline), landuse,
water, waterway, building, road, rail, aeroway, boundary, place, poi. The
website's style (site.js) draws them; MapLibre enlarges zoom 16 for closer
views.

Two layers come from files, not from the database: contour (lines every
10 m, {"ele", "index"}) and depth (sea floor bands, {"depth"}), read from
OGM_TERRAIN (default: terrain/ next to the database; ml/height_publish.py
writes them). Without those files the layers stay empty.

Features of elements tagged ogm:review (drawn by the models, not checked
yet, see ml/map_import.py) carry review=1.

Tiles are cached on disk and rendered on first request. After every save,
the tiles that the changed elements touch (old and new extents, every zoom)
are deleted, so the map shows an edit as soon as it is saved. At startup a
thread renders every tile of the map that is not cached yet, so nobody waits
for a cold cache after a deploy or an import.
"""
import hashlib, json, math, os, sqlite3, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import osmdb

import mapbox_vector_tile
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union

MINZOOM, MAXZOOM = 10, 16
EXTENT = 4096
SCHEMA = 11                      # bump when the layers change: the cache starts afresh
R = 6378137.0
ORIGIN = math.pi * R


# ---------- projection ----------

def merc(coords):
    """[(lon, lat)] -> Web Mercator metres, as an (n, 2) array."""
    a = np.asarray(coords, float)
    x = np.radians(a[:, 0]) * R
    y = np.log(np.tan(np.pi / 4 + np.radians(a[:, 1]) / 2)) * R
    return np.column_stack([x, y])


def tile_bounds_m(z, x, y):
    size = 2 * ORIGIN / (1 << z)
    return (-ORIGIN + x * size, ORIGIN - (y + 1) * size, -ORIGIN + (x + 1) * size, ORIGIN - y * size)


def tile_bounds_ll(z, x, y):
    def lon(xx): return xx / (1 << z) * 360 - 180
    def lat(yy): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / (1 << z)))))
    return lon(x), lat(y + 1), lon(x + 1), lat(y)


def tiles_for_box(minlat, maxlat, minlon, maxlon, z):
    def tx(lon): return int((lon + 180) / 360 * (1 << z))
    def ty(lat):
        r = math.radians(lat); return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * (1 << z))
    for x in range(tx(minlon), tx(maxlon) + 1):
        for y in range(ty(maxlat), ty(minlat) + 1):
            yield x, y


# ---------- what goes where ----------

LANDUSE = [
    (('natural', 'wood'), 'wood'), (('landuse', 'forest'), 'wood'), (('natural', 'scrub'), 'scrub'),
    (('natural', 'wetland'), 'wetland'), (('natural', 'sand'), 'sand'), (('natural', 'beach'), 'sand'),
    (('natural', 'bare_rock'), 'rock'), (('natural', 'grassland'), 'grass'), (('natural', 'heath'), 'scrub'),
    (('landuse', 'grass'), 'grass'), (('landuse', 'meadow'), 'grass'), (('landuse', 'village_green'), 'grass'),
    (('landuse', 'farmland'), 'farmland'), (('landuse', 'orchard'), 'farmland'), (('landuse', 'vineyard'), 'farmland'),
    (('leisure', 'park'), 'park'), (('leisure', 'garden'), 'park'), (('leisure', 'nature_reserve'), 'park'),
    (('leisure', 'golf_course'), 'golf'), (('leisure', 'pitch'), 'pitch'), (('leisure', 'stadium'), 'pitch'),
    (('leisure', 'playground'), 'pitch'), (('leisure', 'sports_centre'), 'pitch'), (('leisure', 'track'), 'pitch'),
    (('landuse', 'cemetery'), 'cemetery'), (('amenity', 'grave_yard'), 'cemetery'),
    (('landuse', 'residential'), 'residential'), (('landuse', 'commercial'), 'commercial'),
    (('landuse', 'retail'), 'commercial'), (('landuse', 'industrial'), 'industrial'), (('landuse', 'railway'), 'industrial'),
    (('landuse', 'port'), 'industrial'), (('landuse', 'construction'), 'industrial'), (('landuse', 'military'), 'military'),
    (('aeroway', 'aerodrome'), 'airport'), (('amenity', 'parking'), 'parking'), (('highway', 'pedestrian'), 'pedestrian'),
    (('place', 'square'), 'pedestrian'), (('amenity', 'school'), 'school'), (('amenity', 'university'), 'school'),
    (('amenity', 'hospital'), 'hospital'),
]
WATER = [('natural', 'water'), ('waterway', 'riverbank'), ('landuse', 'reservoir'), ('landuse', 'basin'),
         ('leisure', 'swimming_pool'), ('natural', 'bay')]
ROAD = {'motorway': 'motorway', 'motorway_link': 'motorway', 'trunk': 'trunk', 'trunk_link': 'trunk',
        'primary': 'primary', 'primary_link': 'primary', 'secondary': 'secondary', 'secondary_link': 'secondary',
        'tertiary': 'tertiary', 'tertiary_link': 'tertiary', 'residential': 'minor', 'unclassified': 'minor',
        'living_street': 'minor', 'road': 'minor', 'service': 'service', 'track': 'track', 'pedestrian': 'path',
        'footway': 'path', 'path': 'path', 'cycleway': 'path', 'bridleway': 'path', 'steps': 'path', 'busway': 'minor'}
ROAD_MINZOOM = {'motorway': 10, 'trunk': 10, 'primary': 11, 'secondary': 11, 'tertiary': 12, 'minor': 13,
                'service': 14, 'track': 14, 'path': 14}
RAIL = {'rail': 'rail', 'light_rail': 'transit', 'subway': 'transit', 'tram': 'transit', 'narrow_gauge': 'rail',
        'monorail': 'transit', 'funicular': 'transit'}
POI_KEYS = ('amenity', 'shop', 'tourism', 'leisure', 'historic', 'man_made', 'office', 'craft', 'sport', 'aeroway',
            'railway', 'public_transport', 'emergency', 'healthcare', 'natural')
PLACE_RANK = {'city': 1, 'town': 2, 'suburb': 3, 'village': 4, 'quarter': 4, 'neighbourhood': 5, 'hamlet': 5,
              'island': 3, 'islet': 5, 'locality': 6, 'square': 6, 'county': 3, 'state': 0, 'region': 0}
PLACE_MINZOOM = {0: 10, 1: 10, 2: 11, 3: 12, 4: 13, 5: 14, 6: 15}
NOT_AREA = {'coastline', 'tree_row', 'cliff', 'ridge', 'arete'}


def is_area(tags, closed):
    if not closed: return False
    if tags.get('area') == 'no': return False
    if tags.get('area') == 'yes': return True
    if 'highway' in tags or 'railway' in tags or 'barrier' in tags or 'waterway' in tags and tags.get('waterway') != 'riverbank':
        return False
    if tags.get('natural') in NOT_AREA: return False
    return True


def landuse_class(tags):
    for (k, v), c in LANDUSE:
        if tags.get(k) == v: return c
    return None


def is_water(tags):
    return any(tags.get(k) == v for k, v in WATER)


# standard heights while a building has no height of its own (metres): by kind, else by footprint
KIND_HEIGHT = {'house': 6, 'detached': 6, 'semidetached_house': 6, 'terrace': 7, 'residential': 9, 'bungalow': 4,
               'apartments': 18, 'hotel': 24, 'commercial': 14, 'office': 16, 'retail': 8, 'supermarket': 7,
               'industrial': 10, 'warehouse': 10, 'hangar': 14, 'garage': 3, 'garages': 3, 'shed': 3, 'kiosk': 3,
               'roof': 4, 'carport': 3, 'church': 15, 'school': 10, 'hospital': 20, 'stadium': 25, 'parking': 12}


# structures drawn as buildings even without building=*, with their standard height (metres)
STRUCTURE_HEIGHT = {'water_tower': 30, 'storage_tank': 10, 'silo': 20, 'gasometer': 30, 'tower': 25}


def is_building(t):
    return 'building' in t and t.get('building') != 'no' or 'building:part' in t or t.get('man_made') in STRUCTURE_HEIGHT


def building_height(t, area, props):
    """(height in metres, estimated?) from height=, building:levels= or a standard height."""
    if 'height' in props: return props['height'], False
    if 'levels' in props: return round(props['levels'] * 3.2 + 1, 1), False
    kind = t.get('building') or t.get('building:part')
    if kind in KIND_HEIGHT: return KIND_HEIGHT[kind], True
    if t.get('man_made') in STRUCTURE_HEIGHT: return STRUCTURE_HEIGHT[t['man_made']], True
    for limit, h in ((80, 4), (300, 7), (1500, 10), (5000, 14)):
        if area < limit: return h, True
    return 18, True


def name_props(tags, out):
    if tags.get('name'): out['name'] = tags['name']
    return out


def invalidate(cache, boxes):
    """Deletes the cached tiles in cache that these (minlat, maxlat, minlon, maxlon) boxes touch."""
    n = 0
    for b in boxes:
        pad = 30 / 111320                         # wide lines and labels reach past an element
        minlat, maxlat, minlon, maxlon = b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad
        for z in range(MINZOOM, MAXZOOM + 1):
            for x, y in tiles_for_box(minlat, maxlat, minlon, maxlon, z):
                try: os.remove(os.path.join(cache, str(z), str(x), f'{y}.pbf')); n += 1
                except FileNotFoundError: pass
    return n


# ---------- the renderer ----------

class Terrain:
    """Contour lines and depth bands from GeoJSON files, in mercator metres, searchable by box."""
    def __init__(self, folder):
        self.layers = {}
        for name, fn in (('contour', 'contours.geojson'), ('depth', 'depth.geojson')):
            path = os.path.join(folder, fn) if folder else None
            if not path or not os.path.exists(path): continue
            geoms, props = [], []
            for f in json.load(open(path))['features']:
                g = shapely.geometry.shape(f['geometry'])
                geoms.append(shapely.transform(g, lambda a: merc(a))); props.append(f['properties'])
            self.layers[name] = (geoms, props, shapely.STRtree(geoms))

    def query(self, name, clip):
        if name not in self.layers: return []
        geoms, props, tree = self.layers[name]
        return [(geoms[i], props[i]) for i in tree.query(clip)]


class Tiles:
    def __init__(self, db, cache_dir, terrain_dir=None):
        """db: the database (osmdb.PG), or the path of a SQLite copy of the
        map (the scripts in ml/)."""
        self.shared = None if isinstance(db, str) else db
        self.db_path = db if isinstance(db, str) else None
        if terrain_dir is None: terrain_dir = os.path.join(os.path.dirname(os.path.abspath(self.db_path or '.')), 'terrain')
        self.terrain_dir = terrain_dir
        self.terrain = Terrain(terrain_dir)
        self.cache = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        # the cache starts afresh when the layers change or new terrain files arrive
        sig = str(SCHEMA)
        for fn in ('contours.geojson', 'depth.geojson'):
            f = os.path.join(terrain_dir, fn)
            if os.path.exists(f): sig += f' {fn}:{os.path.getsize(f)}:{int(os.path.getmtime(f))}'
        stamp = os.path.join(cache_dir, 'schema')
        if not os.path.exists(stamp) or open(stamp).read().strip() != sig:
            import shutil
            for d in os.listdir(cache_dir):
                if d.isdigit(): shutil.rmtree(os.path.join(cache_dir, d), ignore_errors=True)
            open(stamp, 'w').write(sig)
        self.local = threading.local()
        self.land_lock = threading.Lock()
        self.land = None; self.land_sig = None; self.land_checked = 0; self.land_tree = None
        self.land_simple = {}

    def db(self):
        if self.shared is not None: return self.shared
        c = getattr(self.local, 'db', None)
        if c is None:
            c = sqlite3.connect(f'file:{self.db_path}?mode=ro', uri=True, check_same_thread=False)
            c.execute('PRAGMA query_only = 1')
            self.local.db = c
        return c

    # -- cache --

    def path(self, z, x, y): return os.path.join(self.cache, str(z), str(x), f'{y}.pbf')

    def get(self, z, x, y):
        if not (MINZOOM <= z <= MAXZOOM): return None
        p = self.path(z, x, y)
        try:
            with open(p, 'rb') as f: return f.read()
        except FileNotFoundError:
            pass
        data = self.render(z, x, y)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = f'{p}.{threading.get_ident()}.tmp'
        with open(tmp, 'wb') as f: f.write(data)
        os.replace(tmp, p)
        return data

    def invalidate(self, boxes):
        """Deletes the cached tiles that these (minlat, maxlat, minlon, maxlon) boxes touch."""
        return invalidate(self.cache, boxes)

    def prewarm(self, upto=MAXZOOM):
        """Renders every tile of the map up to zoom `upto` that is not cached yet."""
        try:
            r = self.db().execute('SELECT MIN(minlat), MAX(maxlat), MIN(minlon), MAX(maxlon) FROM way_box').fetchone()
            if not r or r[0] is None: return
            for z in range(MINZOOM, upto + 1):
                for x, y in tiles_for_box(*r, z):
                    if not os.path.exists(self.path(z, x, y)): self.get(z, x, y)
                print(f'map tiles of zoom {z} ready', flush=True)
        except Exception as e:
            print(f'prewarm stopped: {e}', file=sys.stderr, flush=True)

    # -- land from the coastline --

    def land_polygons(self):
        """Land as polygons in mercator metres, rebuilt when a coastline way changes."""
        with self.land_lock:
            if self.land is not None and time.time() - self.land_checked < 10: return self.land, self.land_tree
            db = self.db()
            rows = db.execute("""SELECT id, version FROM ways WHERE visible = 1 AND tags LIKE '%"natural": "coastline"%' ORDER BY id""").fetchall()
            sig = hashlib.sha1(json.dumps(rows).encode()).hexdigest()
            self.land_checked = time.time()
            if sig == self.land_sig: return self.land, self.land_tree
            ids = [r[0] for r in rows]
            nds, loc = {}, {}
            for cond, args in osmdb.in_ids(db, 'wn.way_id', ids):
                for w, n, lon, lat in db.execute(f'SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE {cond} ORDER BY wn.way_id, wn.seq', args):
                    nds.setdefault(w, []).append(n); loc[n] = (lon, lat)
            # join the ways end to end into rings
            by_start = {}
            for w, seq in nds.items():
                if len(seq) >= 2: by_start.setdefault(seq[0], []).append(seq)
            rings, used = [], set()
            for w, seq in nds.items():
                if id(seq) in used or len(seq) < 2: continue
                ring = list(seq); used.add(id(seq))
                while ring[-1] != ring[0]:
                    nxt = next((s for s in by_start.get(ring[-1], []) if id(s) not in used), None)
                    if nxt is None: break
                    ring += nxt[1:]; used.add(id(nxt))
                if ring[-1] == ring[0] and len(ring) >= 4: rings.append(ring)
            outer, inner = [], []
            for ring in rings:
                ll = [loc[n] for n in ring]
                s = sum(ll[k][0] * ll[k + 1][1] - ll[k + 1][0] * ll[k][1] for k in range(len(ll) - 1))
                p = Polygon(merc(ll)).buffer(0)
                if p.is_empty: continue
                (outer if s > 0 else inner).append(p)         # land on the left: islands run counter-clockwise
            land = unary_union(outer)
            if inner: land = land.difference(unary_union(inner))
            parts = [g for g in getattr(land, 'geoms', [land]) if not g.is_empty]
            self.land, self.land_tree, self.land_sig, self.land_simple = parts, shapely.STRtree(parts), sig, {}
            return self.land, self.land_tree

    def land_in(self, z, bounds, clip, tol):
        parts, tree = self.land_polygons()
        if not parts: return []
        if z <= 13:
            if z not in self.land_simple:
                simple = [p.simplify(tol) for p in parts]
                self.land_simple[z] = (simple, shapely.STRtree(simple))
            parts, tree = self.land_simple[z]
        out = []
        for i in tree.query(clip):
            g = shapely.clip_by_rect(parts[i], *clip.bounds)
            if not g.is_empty: out.append(g)
        return out

    # -- one tile --

    def render(self, z, x, y):
        db = self.db()
        minlon, minlat, maxlon, maxlat = tile_bounds_ll(z, x, y)
        bm = tile_bounds_m(z, x, y)
        size = bm[2] - bm[0]
        buf = size * 64 / EXTENT
        clip = box(bm[0] - buf, bm[1] - buf, bm[2] + buf, bm[3] + buf)
        tol = size / 512 * 0.5                        # half a screen pixel of a 512 px tile
        min_area = (size / 512 * 2) ** 2              # areas under 2 x 2 screen pixels are left out
        padlon, padlat = (maxlon - minlon) * 64 / EXTENT, (maxlat - minlat) * 64 / EXTENT
        q = (minlat - padlat, maxlat + padlat, minlon - padlon, maxlon + padlon)
        layers = {k: [] for k in ('depth', 'land', 'landuse', 'contour', 'water', 'waterway', 'building', 'road', 'rail', 'aeroway', 'boundary', 'place', 'peak', 'poi')}

        def add(layer, geom, props):
            if geom is None or geom.is_empty: return
            geom = shapely.clip_by_rect(geom, *clip.bounds)
            if geom.is_empty: return
            if z < MAXZOOM: geom = geom.simplify(tol, preserve_topology=geom.geom_type.endswith('Polygon'))
            if geom.is_empty: return
            layers[layer].append({'geometry': geom, 'properties': props})

        def marked(t):
            # what the models drew and nobody has checked yet carries review=1 (site.js highlights it)
            if 'ogm:review' not in t: return add
            return lambda layer, geom, props: add(layer, geom, {**props, 'review': 1})

        for g in self.land_in(z, bm, clip, tol):
            layers['land'].append({'geometry': g, 'properties': {}})
        for g, p in sorted(self.terrain.query('depth', clip), key=lambda gp: gp[1]['depth']):   # deeper on top
            add('depth', g, {'depth': p['depth']})
        for g, p in self.terrain.query('contour', clip):
            if z >= 14 or (z >= 12 and p.get('index')): add('contour', g, dict(p))

        # ways that reach into the tile
        cond, args = osmdb.boxes_touching(db, 'b', *q)
        way_ids = [r[0] for r in db.execute(f'SELECT b.id FROM way_box b WHERE {cond} ORDER BY b.id', args)]
        tags, coords = {}, {}
        for cond, args in osmdb.in_ids(db, 'id', way_ids):
            for w, t in db.execute(f'SELECT id, tags FROM ways WHERE visible = 1 AND tags IS NOT NULL AND {cond} ORDER BY id', args):
                tags[w] = json.loads(t)
        keep = [w for w, t in tags.items() if self.wanted_way(t, z)]
        for cond, args in osmdb.in_ids(db, 'wn.way_id', keep):
            for w, lon, lat in db.execute(f'SELECT wn.way_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE {cond} ORDER BY wn.way_id, wn.seq', args):
                coords.setdefault(w, []).append((lon, lat))
        for w in keep:
            c = coords.get(w)
            if not c or len(c) < 2: continue
            t = tags[w]
            closed = len(c) >= 4 and c[0] == c[-1]
            pts = merc(c)
            if is_area(t, closed):
                poly = Polygon(pts)
                if not poly.is_valid: poly = poly.buffer(0)
                self.area(t, poly, z, marked(t), min_area)
            else:
                self.line(t, LineString(pts), z, marked(t))

        # multipolygons and boundaries
        cond, args = osmdb.boxes_touching(db, 'b', *q)
        rel_ids = [r[0] for r in db.execute(f'SELECT b.id FROM relation_box b WHERE {cond} ORDER BY b.id', args)]
        for r_id in rel_ids:
            row = db.execute('SELECT tags FROM relations WHERE id = ? AND visible = 1', (r_id,)).fetchone()
            if not row or not row[0]: continue
            t = json.loads(row[0])
            if t.get('type') == 'multipolygon':
                poly = self.multipolygon(db, r_id)
                if poly is not None: self.area(t, poly, z, marked(t), min_area)
            elif t.get('type') == 'boundary' and z >= 10:
                for m_ in db.execute("SELECT ref FROM relation_members WHERE relation_id = ? AND type = 'way'", (r_id,)).fetchall():
                    c = db.execute('SELECT n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE wn.way_id = ? ORDER BY wn.seq', m_).fetchall()
                    if len(c) >= 2:
                        add('boundary', LineString(merc(c)), {'admin_level': int(t.get('admin_level', 8)) if str(t.get('admin_level', '8')).isdigit() else 8})

        # points
        join, cond, args = osmdb.nodes_inside(db, 'n', minlat, maxlat, minlon, maxlon)
        for n_id, lon, lat, t in db.execute(f'SELECT n.id, n.lon, n.lat, n.tags FROM nodes n {join} WHERE {cond} AND n.tags IS NOT NULL ORDER BY n.id', args):
            t = json.loads(t)
            p = Point(merc([(lon, lat)])[0])
            self.point(t, p, z, layers)

        # large areas first, so the smaller ones on top of them stay visible (as on openstreetmap.org)
        layers['landuse'].sort(key=lambda f: -f['geometry'].area)
        payload = [{'name': k, 'features': v} for k, v in layers.items() if v]
        return mapbox_vector_tile.encode(payload, default_options={
            'quantize_bounds': bm, 'extents': EXTENT, 'y_coord_down': False,
            'on_invalid_geometry': mapbox_vector_tile.encoder.on_invalid_geometry_make_valid})

    def wanted_way(self, t, z):
        if is_building(t): return z >= 14
        hw = t.get('highway')
        if hw in ROAD: return z >= ROAD_MINZOOM[ROAD[hw]]
        if t.get('railway') in RAIL: return z >= (11 if RAIL[t['railway']] == 'rail' else 13)
        if 'aeroway' in t: return z >= 12
        if t.get('waterway'): return z >= (10 if t['waterway'] in ('river', 'canal', 'riverbank') else 13)
        return bool(landuse_class(t) or is_water(t) or t.get('place') or t.get('boundary'))

    def area(self, t, poly, z, add, min_area):
        if poly.is_empty or poly.area < min_area: return
        if is_building(t):
            if z < 14: return
            props = {}
            for k in ('height', 'building:levels'):
                if k in t:
                    try: props['height' if k == 'height' else 'levels'] = float(str(t[k]).split()[0])
                    except ValueError: pass
            props['render_height'], est = building_height(t, poly.area, props)
            if est: props['estimated'] = 1
            try: props['render_min_height'] = float(str(t.get('min_height', 0)).split()[0]) if 'min_height' in t else 3.2 * float(t.get('building:min_level', 0))
            except ValueError: pass
            add('building', poly, name_props(t, props))
            return
        if is_water(t):
            add('water', poly, name_props(t, {'class': 'pool' if t.get('leisure') == 'swimming_pool' else 'lake'}))
        else:
            c = landuse_class(t)
            if c: add('landuse', poly, {'class': c})
        if t.get('place') in PLACE_RANK and t.get('name') and z >= PLACE_MINZOOM[PLACE_RANK[t['place']]]:
            add('place', poly.representative_point(), {'class': t['place'], 'name': t['name'], 'rank': PLACE_RANK[t['place']]})
        elif t.get('name') and z >= 15 and (is_water(t) or landuse_class(t) in ('park', 'wood', 'golf', 'cemetery', 'airport')):
            add('poi', poly.representative_point(), {'class': landuse_class(t) or 'water', 'name': t['name'], 'area': 1})
        if t.get('amenity') == 'parking' and z >= 15:              # a P for every car park, named or not
            props = {'class': 'parking', 'area': 1}
            if t.get('parking'): props['parking'] = t['parking']
            add('poi', poly.representative_point(), name_props(t, props))

    def line(self, t, ln, z, add):
        hw = t.get('highway')
        if hw in ROAD:
            props = {'class': ROAD[hw]}
            if hw.endswith('_link'): props['ramp'] = 1
            if t.get('bridge') and t['bridge'] != 'no': props['brunnel'] = 'bridge'
            elif t.get('tunnel') and t['tunnel'] != 'no': props['brunnel'] = 'tunnel'
            if t.get('oneway') in ('yes', '1', '-1'): props['oneway'] = 1
            if t.get('ref'): props['ref'] = t['ref']
            try: props['layer'] = int(t.get('layer', 0))
            except ValueError: pass
            add('road', ln, name_props(t, props))
        elif t.get('railway') in RAIL:
            props = {'class': RAIL[t['railway']]}
            if t.get('bridge') and t['bridge'] != 'no': props['brunnel'] = 'bridge'
            elif t.get('tunnel') and t['tunnel'] != 'no': props['brunnel'] = 'tunnel'
            add('rail', ln, name_props(t, props))
        elif t.get('aeroway') in ('runway', 'taxiway'):
            add('aeroway', ln, {'class': t['aeroway']})
        elif t.get('waterway'):
            add('waterway', ln, name_props(t, {'class': t['waterway']}))
        elif t.get('boundary') == 'administrative':
            add('boundary', ln, {'admin_level': int(t['admin_level']) if str(t.get('admin_level', '')).isdigit() else 8})

    def point(self, t, p, z, layers):
        if t.get('place') in PLACE_RANK and t.get('name'):
            rank = PLACE_RANK[t['place']]
            if z >= PLACE_MINZOOM[rank]:
                layers['place'].append({'geometry': p, 'properties': {'class': t['place'], 'name': t['name'], 'rank': rank}})
            return
        if t.get('natural') in ('peak', 'hill', 'volcano') and t.get('name'):
            if z >= 12:
                props = {'class': t['natural'], 'name': t['name']}
                try: props['ele'] = int(float(str(t.get('ele', '')).split()[0]))
                except (ValueError, IndexError): pass
                layers['peak'].append({'geometry': p, 'properties': props})
            return
        if z < 15: return
        if t.get('railway') in ('level_crossing', 'crossing', 'switch', 'buffer_stop', 'milestone', 'signal'): return   # parts of the track, not places
        cls = next((t[k] for k in POI_KEYS if k in t), None)
        if cls or t.get('name'):
            layers['poi'].append({'geometry': p, 'properties': name_props(t, {'class': cls or 'other'})})

    def multipolygon(self, db, r_id):
        outer, inner = [], []
        for ref, role in db.execute("SELECT ref, role FROM relation_members WHERE relation_id = ? AND type = 'way' ORDER BY seq", (r_id,)).fetchall():
            c = db.execute('SELECT n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE wn.way_id = ? ORDER BY wn.seq', (ref,)).fetchall()
            if len(c) >= 2: (inner if role == 'inner' else outer).append(LineString(merc(c)))
        if not outer: return None
        outs = list(polygonize(linemerge(outer)))
        if not outs: return None
        g = unary_union(outs)
        if inner:
            ins = list(polygonize(linemerge(inner)))
            if ins: g = g.difference(unary_union(ins))
        return g


if __name__ == '__main__':
    # python3 osm/tiles.py prewarm DB CACHE_DIR [TERRAIN_DIR]: render every tile not cached yet;
    # DB is - for the PostgreSQL database (OGM_DATABASE_URL), or the path of a SQLite copy
    if len(sys.argv) >= 4 and sys.argv[1] == 'prewarm':
        db = osmdb.connect(None, max_size=2) if sys.argv[2] == '-' else sys.argv[2]
        Tiles(db, sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None).prewarm()
