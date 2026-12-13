# OpenGTAMap

An open, community-edited map of Leonida that works like openstreetmap.org:
people sign up, edit the map in the browser with
[iD](https://github.com/openstreetmap/iD) (the editor of openstreetmap.org),
and every change is kept with its author and its earlier versions.
Roads are ways with shared junction nodes, areas are closed ways or
multipolygon relations, points of interest are tagged nodes, and everything
carries OSM tags. iD's presets, tag editor, validator, undo and keyboard
shortcuts all work.

## Build the data

Needs the Python 3.13 environment with vtracer (see
`tools/vectorize_gtadb.py`), plus scikit-image, sknw, shapely and
networkx, and the GTADB tiles in `source/gtadb`.

```sh
python tools/build_world.py --workers 6   # every 512 m square: vectorise, derive roads, about an hour
python tools/merge_world.py               # squares -> osm/leonida.db (SQLite)
python osm/pg_import.py osm/leonida.db    # into an empty PostgreSQL database (OGM_DATABASE_URL)
```

`build_world.py` writes one file per square to `build/world/cells/` and
skips squares already done, so an interrupted run carries on.
`merge_world.py` never overwrites an existing database unless given
`--force`, and then copies it to `leonida.db.bak` first: once the database
has been edited, it is the source of truth, not the build.

What the build produces, as OSM tags:

| From the map | Tags |
| --- | --- |
| Highway carriageways (one line each) | `highway=motorway` |
| Streets and lanes | `highway=residential` (reclassify in the editor) |
| Elevated railway | `railway=rail` |
| Roofs | `building=yes` |
| Lakes, rivers, canals | `natural=water` |
| Dark green | `natural=wood` |
| Light green | `landuse=grass` |
| Sand | `natural=sand` |
| Open highway ends the tracer could not resolve | `fixme=*` on the end node |

## Run the site

```sh
osm/fetch_id.sh                            # once: iD, Leaflet and two small libraries into build/id
python osm/server.py                       # prints the address to open
```

The server listens on every network interface (port 8800), so any browser on
the local network can open the printed address. macOS asks once whether
Python may accept incoming connections. It needs the Python environment with
OpenCV (for the map tiles beyond zoom 18).

| Page | What it shows |
| --- | --- |
| `/` | The map (`#map=zoom/lat/lon`), recent changes, "Edit this area" |
| `/edit` | iD, logged in as you (log in first) |
| `/history` | Every changeset, newest first |
| `/changeset/N` | One changeset: comment, author, extent, every element it touched |
| `/node/N`, `/way/N`, `/relation/N` | An element: its tags, map, and every version with author and tag changes |
| `/user/NAME` | A mapper's profile and changesets |
| `/signup`, `/login`, `/account` | Accounts |
| `/copyright` | Sources and licences |

### The map

The home page, changeset and element pages show OpenGTAMap's own map: vector
tiles rendered from the database (`tiles.py`, `/vt/{z}/{x}/{y}.pbf`, zoom 10
to 16) and drawn by MapLibre GL JS with the style in `site.js`, in colours
close to openstreetmap.org's. Land comes from the `natural=coastline` ways
(land on their left, as in OSM); everything else from the tags.

- Tiles are cached on disk (`vt-cache/` next to the database, or
  `OGM_VT_CACHE`); at startup a background thread renders every tile not
  cached yet (about 1,300 for the whole map), the rest on first request.
- After every save the tiles the changed elements touch are deleted, so an
  edit shows on the map at once (browsers keep a tile for a minute).
- "Official map" switches to the GTADB tiles for comparison; iD keeps them
  as its background for tracing.
- Labels use the fonts of demotiles.maplibre.org.
- Relief and sea depth come from files in `terrain/` next to the database
  (or `OGM_TERRAIN`), written by `ml/height_publish.py`: contour lines and
  depth bands go into the vector tiles (layers `contour` and `depth`), and
  `/dem/{z}/{x}/{y}.png` serves Terrain-RGB tiles for the hillshade.
- *3D* tilts the map and raises the buildings from zoom 15: height= or
  building:levels= where mapped, otherwise a standard height by kind
  (house 6 m, apartments 18 m, ...) or footprint (4 to 18 m), drawn a shade
  lighter. Standard heights are not written into the data.
- The tiles are rendered ahead in a separate process at low priority, so
  the site and the API stay responsive while a whole new cache is built.

### Accounts

- Anyone can sign up with a display name, an email address and a password.
  The first person to sign up becomes administrator.
- Passwords are stored as PBKDF2-SHA256 hashes. A login lasts 30 days
  (HttpOnly cookie); after 10 failed attempts from one address, logins pause
  for 10 minutes. Changing the password logs out every other browser.
- Administrators can suspend an account on its profile page, which also logs
  it out everywhere. More from the command line: `python osm/admin.py`
  (`users`, `role`, `suspend`, `unsuspend`, `reassign`, `rename`,
  `reset-link`, and `apply` for an osmChange file as one changeset).
- Editing needs a confirmed email address. Signing up mails a link (48
  hours); until it is opened the account can look around but not edit
  (`/edit`, OAuth logins and the API's writes send it to `/confirm`). A new
  address in the settings needs the current password and counts once its
  link is opened; the old address gets a notice. Accounts from before
  confirmation count as confirmed; `admin.py confirm NAME` confirms one by hand.
- "Forgot your password?" (`/forgot`) mails a one-time link (1 hour). The
  answer is the same whether the account exists or not; one address can ask
  for at most 5 mails an hour, one account for one reset link per 10 minutes.
  `admin.py reset-link NAME` still prints a link (24 hours) for an account
  without an address.
- Mail (`osm/mail.py`) goes out over SMTP with STARTTLS, in a background
  thread, never retried. Server, account and addresses come from a JSON
  file (`OGM_MAIL_CONFIG`) or environment variables; without them (local
  development) every mail is printed to the log instead, links included.
  `admin.py mail-test ADDRESS` sends one test mail.

### Editing and history

- `/edit` hands iD an API token for your browser session; logging out of the
  site logs the editor out too. Other OSM editors (JOSM, for example) log in
  with OAuth 2 and PKCE through `/oauth2/authorize` and `/oauth2/token`.
- The API accepts only these tokens, never the site's cookie, so no other web
  page can edit in a visitor's name. A changeset can only be written and
  closed by its owner; saving over a newer version is refused (409), as on
  openstreetmap.org.
- Every edit moves the version it replaces into a history table
  (`osmdb.py`), so nothing is ever lost. The API serves it as
  `/api/0.6/{node|way|relation}/N/history` and `/N/VERSION`; iD's history
  panel (Shift+Ctrl+H) shows it too.
- iD calls the map **OpenGTAMap**: the server rewrites iD's interface texts
  (`BRAND` in `server.py`), and "View on OpenGTAMap" opens the element's page.

### In the editor

- Data loads from zoom 16 on, as on openstreetmap.org.
- The background is the official map (GTADB tiles, from
  `tools/gtadb_tiles.py`), enlarged beyond zoom 18.
- **Union areas** (button, or Shift+U) merges the selected touching areas
  into one: roof faces into a building, pieces of a park into one park. iD
  itself can only group areas into a multipolygon.
- **Checking what the models drew:** the roads, surfaces and buildings
  that `ml/map_import.py` loaded carry `ogm:review=model` until a mapper
  has checked them. *Unchecked* outlines them in magenta. *Next unchecked*
  (Shift+J) selects the nearest one; *Checked* (Shift+K) removes the tag
  from the selection (and from its multipolygon), and saving keeps that.
  The home page's map has the same *Unchecked* switch with the number
  left; `/review/count` and `/review/next?lat=&lon=` serve both.
- Districts: draw an area and pick a preset such as *Neighbourhood*
  (`place=neighbourhood`) or *Suburb*; or a boundary relation.
- Curves are polylines with nodes, as in OSM: add nodes on a bend, or use
  *Circularize* (O), *Straighten* (S), *Square* (Q) and *Reflect*.
- iD follows the browser's language; add `&locale=en` to the address for English.

## Export

```sh
python osm/export.py                       # build/osm/leonida.osm and leonida.geojson
```

`leonida.osm` is plain OSM XML for the vector tile build (osmium, tilemaker,
planetiler). The database itself (PostgreSQL) is not in the repository;
back it up with `pg_dump` or export it. `python osm/snapshot.py leonida.db`
writes a SQLite copy of the map for the scripts in `ml/` (no e-mail
addresses, passwords or sessions).

## Coordinates

The map's own (`data/crs.json`): longitude = X / 111320, latitude =
Y / 111320, in in-game metres. Leonida lies around 0°/0°, where Web Mercator
is undistorted, so iD's scale bar and lengths are in-game metres.

Map tiles © GTADB.ORG and contributors, CC BY 4.0 ("GTA VI Map Tiles
(CC BY 4.0) — https://map.gtadb.org").
