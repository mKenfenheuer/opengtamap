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

## The whole map

```sh
python ml/map_windows.py build/ml/map/win          # 2048 px windows, 1792 px apart
# on a GPU machine: SAM-Road and area_infer.py per window -> roads/, areas/
python ml/map_merge.py build/ml/map                # roads.geojson, areas.geojson
python ml/map_preview.py build/ml/map build/ml/map/preview
python ml/map_import.py leonida.db build/ml/map build/ml/import.osc.gz
python osm/admin.py --db leonida.db apply build/ml/import.osc.gz --user "OpenGTAMap import" --comment "..."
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

OpenStreetMap data © OpenStreetMap contributors, ODbL; it is used to train
the models and is not copied into the map.
