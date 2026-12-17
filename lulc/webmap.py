"""Interactive HTML map: one switchable layer per year, plus the change layer."""

from pathlib import Path

import folium
import numpy as np
from branca.element import MacroElement, Template

from . import config, plots


def _rgba(classes, colours, alpha=0.85):
    lut = np.zeros((256, 4), dtype='uint8')
    for code, hexcol in colours.items():
        h = hexcol.lstrip('#')
        lut[code] = [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [int(alpha * 255)]
    return lut[classes]


def build(maps, out_file):
    w, s, e, n = config.BOUNDS
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=9, tiles='OpenStreetMap', control_scale=True)
    folium.TileLayer('Esri.WorldImagery', name='Satellite (Esri)').add_to(m)
    colours = {c: v[1] for c, v in config.CLASSES.items()}
    years = list(maps)
    for k, y in enumerate(years):
        folium.raster_layers.ImageOverlay(_rgba(maps[y], colours), bounds=[[s, w], [n, e]],
                                          mercator_project=True, name=f'Land cover {y}',
                                          show=(k == len(years) - 1)).add_to(m)
    cat = plots.change_categories(maps[years[0]], maps[years[-1]])
    cat_codes = np.where(cat > 0, cat, 0).astype('uint8')  # hide "no change" and off-map
    cat_cols = {i: c for i, (_, c) in enumerate(plots.CHANGE_CATS) if i > 0}
    folium.raster_layers.ImageOverlay(_rgba(cat_codes, cat_cols, 0.9), bounds=[[s, w], [n, e]],
                                      mercator_project=True, name=f'Change {years[0]}–{years[-1]}',
                                      show=False).add_to(m)
    folium.GeoJson(str(Path(__file__).resolve().parent.parent / 'data' / 'nyanza_counties.geojson'),
                   name='Counties', style_function=lambda _: {'color': '#fff', 'weight': 1.2, 'fillOpacity': 0},
                   tooltip=folium.GeoJsonTooltip(fields=['county'], aliases=['County'])).add_to(m)

    rows = ''.join(f'<div><span style="background:{c}"></span>{config.CLASSES[k][0]}</div>'
                   for k, c in colours.items())
    rows += '<div style="margin-top:6px;color:#666">Change layer</div>' + ''.join(
        f'<div><span style="background:{c}"></span>{name}</div>' for name, c in plots.CHANGE_CATS[1:])
    legend = MacroElement()
    legend._template = Template('''{% macro html(this, kwargs) %}
<div style="position:fixed;bottom:24px;left:12px;z-index:9999;background:#fff;padding:8px 10px;
 border-radius:6px;font:12px sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.3)">
<b>Land cover</b>''' + rows + '''</div>
<style>.leaflet-container span{display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:middle}</style>
{% endmacro %}''')
    m.get_root().add_child(legend)
    folium.LayerControl(collapsed=False).add_to(m)
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_file))
