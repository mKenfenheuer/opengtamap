# Reading the map with models

The roads traced by `tools/` from the GTA map were not good enough, and
fixing them by rules did not work. So two vision models read the map
instead. They learn from OpenStreetMap data drawn in the GTA map's style:
Leonida is modelled on Florida, so Miami, Tampa, Orlando and the Los Angeles
hills are the closest real thing there is.

- **Roads:** [SAM-Road](https://github.com/htcr/sam_road) (keypoints, road
  mask and topology), trained on 2048 px regions in its CityScale format.
- **Surfaces and buildings:** a U-Net (resnet34, segmentation_models_pytorch)
  with nine classes (ground, water, park, natural, sand, paved, building,
  road, rail) plus a channel for the edges between buildings.

Both train on a single GPU (an RTX 3090 is enough) in Docker.

## Training data

1. `osm_extract.py` pulls roads, railways, car parks, buildings, water,
   green, sand and coastline out of an OSM extract into local metres.
2. `make_tiles.py` draws them in the GTA style at 0.5 m per pixel (the
   scale of GTADB level 6): roads with their local width, motorway
   carriageways in cream with lane lines, railways, roofs in three shades,
   car parks as ground with their aisles as roads.
3. `make_regions.py` writes 2048 px regions with their road graphs
   (SAM-Road) and, with `--areas`, the class and building maps (U-Net).
4. `audit_regions.py` checks every region at full resolution before a
   training run: roads drawn but not labelled, labelled but not drawn, ground
   that looks like a road, carriageways that merged.

Water is drawn the way the GTA map shades it, light along every shore and
darker further out; it is still one class, water. The surface model also
learns from the Everglades, the Ten Thousand Islands and Florida Bay
(`make_regions.py --water` picks cells by water instead of roads), and from
regions cut from the GTA map itself (`gta_regions.py`): there the map's
water colour labels the water, mappers' surfaces are drawn in, the old
model's answer stands elsewhere and doubtful pixels stay unlabelled.

```sh
python ml/osm_extract.py source/osm/florida-latest.osm.pbf build/ml/glades.pkl --bbox=-81.85,25.05,-80.40,26.10
python ml/make_regions.py build/ml/glades.pkl build/ml/areas3 --count 150 --start 900 --min-roads 0 --water --areas
python ml/gta_regions.py build/ml/map map.db build/ml/gta_regions --count 60 --start 5000 --hold=-4336,1308,-3672,1796
python ml/area_train.py build/ml/areas3 build/ml/areas_run3 --init areas_run2.pt --gta build/ml/gta_regions --gta-share 0.2
```

```sh
python ml/osm_extract.py source/osm/florida-latest.osm.pbf build/ml/miami.pkl --bbox=-80.50,25.40,-80.05,26.40
python ml/make_regions.py build/ml/miami.pkl build/ml/regions6 --count 400 --areas
python ml/audit_regions.py build/ml/miami.pkl build/ml/regions6
```

## Measuring

`evaluate.py OUT_DIR --gt build/ml/gt_port.json` compares the model's roads
in the port with the roads mappers corrected there by hand (changesets 2, 3
and 6): false and missed roads, false and missed junctions, breaks. A
training round counts only if it lowers that number.

`area_eval.py WEIGHTS build/ml/map/win --skip build/ml/gta_regions/regions.json`
measures the surface model on the GTA map windows it did not train on: how
much of the map's water it finds and how much water it claims where there is
none, and what it took the missed water for.

## The whole map

```sh
python ml/map_windows.py build/ml/map/win          # 2048 px windows, 1792 px apart
# on a GPU machine: SAM-Road and area_infer.py per window -> roads/, areas/
python ml/map_merge.py build/ml/map                # roads.geojson, areas.geojson
python ml/map_preview.py build/ml/map build/ml/map/preview
python osm/snapshot.py leonida.db                  # a SQLite copy of the map, for the scripts here
python ml/map_import.py leonida.db build/ml/map build/ml/import.osc.gz
python osm/admin.py apply build/ml/import.osc.gz --user "OpenGTAMap import" --comment "..."
```

- `refine.py` straightens SAM-Road's graph: it snaps the lines to the
  middle of the road mask, smooths them, joins junctions that lie close
  together and removes spurs, small loops and false links onto overpasses.
- `area_vectorize.py` turns the class map into polygons with OSM tags and
  cuts buildings apart along the predicted edges.
- `map_merge.py` keeps the core of each window, joins lines across the
  seams and gives roads a class from the map (cream is a motorway, otherwise
  the road's width decides).
- `map_import.py` writes the osmChange. It replaces what is left of the
  first vectorised import and leaves railways, the coastline and every
  mapper's edits alone. Old roads stay within 50 m of anything a mapper
  touched. Everything new carries `ogm:review=model` until a mapper has
  checked it (see `osm/README.md`).

## Motorway directions

`motorway_direction.py DB OUT.osc` points every motorway the models drew in
the direction of travel. Leonida drives on the right, so the opposite
carriageway lies on the left; ways that continue one another straight on
form one carriageway and share its direction, and neighbours count by the
length of their carriageway (a long opposite carriageway outvotes a ramp
beside it). Ramps take their direction from their junctions (an exit leaves
beside an outgoing way, an entry beside an incoming one).

## Heights and water depth

GTADB's 3D view has an elevation grid of Leonida: a height every 10 m, from
the sea bed (-300 m) to Mount Kalaga (403 m). It is not in GTADB's
repository; it was saved once from map.gtadb.org into
`source/gtadb-elevation/elevation.bin` (not committed).

1. `height_data.py` puts the official map, the Yanis V18 community map and
   the grid on one raster of 2 m per pixel (5 x 5 pixels per grid value).
2. `height_train.py` trains a U-Net to add what the maps show below the
   grid's resolution: it gets the grid coarsened to 20-40 m and must match
   the 10 m grid. On held-out land it does (40 m to 10 m: 1.03 m RMSE,
   bicubic 1.21 m; 20 m to 10 m: 0.59 m, bicubic 0.64 m). `height_eval.py`
   splits that by land, shallow and deep water.
3. `height_infer.py` gives it the full 10 m grid: a height map of 2 m.
4. `height_publish.py` writes contour lines (every 10 m), depth bands of
   the sea floor and Terrain-RGB tiles for MapLibre's hillshade; the site
   reads them from `terrain/` next to the database.

```sh
python ml/height_data.py build/ml/height
# on a GPU machine: height_train.py, then height_infer.py -> build/ml/height/model2/height2m.npy
python ml/height_publish.py build/ml/height/model2/height2m.npy build/ml/height/grid.json build/ml/height/model2/terrain
rsync -a build/ml/height/model2/terrain/ SERVER:/mnt/opengtamap/data/terrain/
```

## Wetlands, fields and industry

`yanis_areas.py DB build/ml/height OUT.osc` reads three kinds the official
map does not tell apart from the Yanis V18 community map (traced on the
official map, so it lies on it): wetlands and industrial areas by their
legend colours, farm fields by the density of their stripes. The masks are
closed over roads and labels, freed of pieces under 2,000 m^2, smoothed and
cut to the land. Unchecked scrub and grass lying 60 % or more inside a
wetland or field takes its kind; the rest becomes new polygons, tagged
ogm:review=model.

## Names

`gtadb_places.py DB OUT.osc` turns GTADB's landmark list (in-game names
"Name, Neighbourhood, Town" at in-game positions, CC BY 4.0) into place
nodes (city, towns, islands, counties, suburbs and neighbourhoods, each at
the medoid of its landmarks), points of interest (categories with an OSM
tag) and names of the buildings and water named landmarks stand in.

`gtadb_names.py DB HEIGHT2M.npy GRID.json OUT.osc` adds the summits GTADB
names (moved to the highest point of the height map within 300 m, with
their height) and street names from landmark addresses: the road stroke the
landmarks of a street sit nearest to, and its continuations on the same
line, get the name between the outermost landmarks.

`smooth_areas.py --buildings` straightens the buildings and squares the
models drew (Douglas-Peucker at 0.75 m): slanted walls lose the steps of
the pixels, corners stay.

## Railways

`rail_detect.py DB build/ml/height OUT.osc` reads railways (purple),
Metrorail (magenta, a pair of lines) and Metromover (pink) off the Yanis
map at 1 m per pixel, thins each to its centre line and builds a graph with
shared switch nodes (skimage, sknw), cuts spurs under 20 m, drops pieces
under 60 m, smooths the lines and replaces the railways of the first
vectorised import, which had hooks and false links at switches.
`rail_crossings.py DB OUT.osc` then puts a railway=level_crossing node into
track and road where they cross at grade (motorways excepted) and lifts the
elevated Metrorail and Metromover onto layer 1.

## Shores and bridges

`water_islands.py DB OUT.osc` lets land and water share their outlines, as
mapped by hand on the first islands: an island's land cover polygon becomes
the inner ring of the water multipolygon around it, and with `--lakes` a
lake becomes the inner ring of the grass or scrub around it. Old rings for
the same island or lake go; where the land cover covers less than 85 % of
such a ring (built-up ground), it stays.

`bridges.py DB OUT.osc` splits roads and railways where they run over water
(lakes, canals, the sea), and motorways where they cross other roads or
railways, and tags those pieces bridge=yes, layer=1. `overpasses.py DB
OUT.osc` decides, where two motorways cross, which one the game's map shows
on top (it runs through unbroken) and lifts it onto the layer above the
other.

## Street names and route numbers

`yanis_labels.py DATA_DIR OUT.json` reads every label of the Yanis map with
OCR (RapidOCR, `pip install rapidocr onnxruntime`), and the route shields
apart: Interstate (blue with a red band), US (a shield), State Road (a
square with Florida in it), County Road (a blue pentagon).
`yanis_names.py DB LABELS.json OUT.osc --shields SHIELDS.json` puts a street
label on the road under it and along the straight continuation of that road
(up to 450 m from the label), and a shield's number on its road and, for a
motorway, the opposite carriageway (up to 2 km, other roads 1 km). OCR slips
("CatalanBlvd", "SW-7th-Ave") are evened out.

## Road classes

`road_network.py DB DATA_DIR OUT.osc` gives roads the class their place in
the network asks for: narrow cream connectors between motorways and grey
exits and entries become motorway_link (pointing the way traffic flows),
lines the model drew on a motorway's median go, the streets that the
fastest routes between 300 points across the map use most become primary,
secondary and tertiary, and numbered routes at least primary (US),
secondary (State Road) or tertiary (County Road). Classes only go up.

## Airports, coast and built-up areas

- `aeroways.py DB DATA_DIR OUT.osc --labels LABELS.json` finds the runways
  (white bars on the Yanis map, joined across taxiways and labels) and the
  airport grounds around them, named as GTADB's addresses name them, and
  removes road bits the road model drew on runways.
- `coast_share.py DB OUT.osc` clips beaches, scrub and grass along the sea to
  the coastline, grows them up to it where they stopped short, and lets them
  run over the coastline's own nodes. Areas with more than a quarter in the
  sea (mostly small islands whose old coastline is too small) stay as they
  are, for a mapper to decide.
- `landuse_built.py DB OUT.osc` draws residential and commercial areas around
  clusters of buildings, cut along the main roads; large footprints or dense
  cover make an area commercial.

Real building heights cannot be read from the sources: the official map is a
flat top view, and GTADB's elevation grid is ground only (inside large
buildings it lies 0.1 m above the street, in the median). The map keeps its
standard heights by kind and size.

## Learning from the mappers

`checked_export.py DB OUT.geojson` collects what mappers did with the models'
work: confirmed, corrected (with the model's geometry beside the mapper's),
deleted (false detections) and added (missed ones). These are labels from
GTA's own map; once there are a few hundred, they are the training and test
regions for the next round.

## What to check first

`review_score.py DB DATA_DIR OUT.json` scores every unchecked element by how
well the game's map agrees with it (road colour under a road, building
colour under a footprint, and so on). The server reads the file
(`review_score.json` next to the database): the editor's *Least sure* goes
to the element nearby that scores lowest, *Confirm sure ones* checks all in
view that score 0.9 or more. Run it again after each import.

OpenStreetMap data © OpenStreetMap contributors, ODbL; it is used to train
the models and is not copied into the map.
