import base64
import json
import streamlit as st
import pandas as pd
import pydeck as pdk
from utils.purok import purok_table, PUROK_COORDS
from utils.scoring import LEVEL_MEANING, LEVEL_BANDS

# Heat colors (low -> high): green rim, yellow, orange, red core. Red = lowest awareness = seminar priority.
GLOW = [[0, 200, 0, 0], [0, 200, 0, 150], [130, 225, 0, 190], [255, 230, 0, 215],
        [255, 140, 0, 235], [255, 0, 0, 255]]

# Satellite imagery with place names (Esri World Imagery), passed to the map as an inline style.
_ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services"
SATELLITE_STYLE = "data:application/json;base64," + base64.b64encode(json.dumps({
    "version": 8,
    "sources": {
        "sat": {"type": "raster", "tileSize": 256, "maxzoom": 18, "attribution": "Esri, Maxar, Earthstar Geographics",
                "tiles": [_ESRI + "/World_Imagery/MapServer/tile/{z}/{y}/{x}"]},
        "names": {"type": "raster", "tileSize": 256, "maxzoom": 18,
                  "tiles": [_ESRI + "/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"]},
    },
    "layers": [{"id": "sat", "type": "raster", "source": "sat"}, {"id": "names", "type": "raster", "source": "names"}],
}).encode()).decode()


def render(ctx):
    st.subheader("Purok Awareness Map")
    t = purok_table(ctx)
    if t is None:
        st.warning("No purok column was found. Upload the workbook whose item 5 lists the puroks of Barangay San Marcos.")
        return
    t["Seminar priority"] = t["Awareness"].rank(method="min").astype(int)
    lowest = t["Awareness"].idxmin()

    a, b, c = st.columns(3)
    a.metric("Lowest awareness: hold seminar here", lowest,
             f"{t.loc[lowest, 'Awareness (%)']:.1f}% · {t.loc[lowest, 'Awareness level']}", delta_color="off")
    b.metric(f"Responses in {lowest}", int(t.loc[lowest, "Respondents"]))
    c.metric("Total responses", int(t["Respondents"].sum()))

    basemap = st.radio("Basemap", ["Satellite", "Street map"], horizontal=True)

    m = t.reset_index()
    m = m[m["Purok"].isin(PUROK_COORDS)].copy()
    m["lat"] = m["Purok"].map(lambda p: PUROK_COORDS[p][0])
    m["lon"] = m["Purok"].map(lambda p: PUROK_COORDS[p][1])
    shade = (m["Awareness"].rank(ascending=False) - 1) / max(len(m) - 1, 1)  # 1 = lowest awareness
    m["w"] = 0.15 + 0.85 * shade
    m["label"] = m.apply(lambda r: f"{r['Purok']}\n{int(r['Respondents'])} responses\n{r['Awareness level']} ({r['Awareness (%)']:.0f}%)", axis=1)
    m["aw"] = m.apply(lambda r: f"{r['Awareness']:.2f} / 5 ({r['Awareness (%)']:.1f}%)", axis=1)
    m["n"] = m["Respondents"].astype(int)
    m["prio"] = m["Seminar priority"].astype(int)

    glow = pdk.Layer("HeatmapLayer", data=m, get_position="[lon, lat]", get_weight="w", radius_pixels=48,
                     intensity=2.0, threshold=0.01, color_range=GLOW, opacity=0.9, aggregation='"SUM"', pickable=False)
    dots = pdk.Layer("ScatterplotLayer", data=m, get_position="[lon, lat]", get_fill_color=[255, 255, 255, 255], get_radius=25,
                     radius_min_pixels=5, radius_max_pixels=7, stroked=True, get_line_color=[20, 20, 20, 255],
                     line_width_min_pixels=1, pickable=True)
    labels = pdk.Layer("TextLayer", data=m, get_position="[lon, lat]", get_text="label", get_size=14,
                       get_color=[255, 255, 255, 255], get_pixel_offset=[0, -38], background=True,
                       get_background_color=[0, 0, 0, 165], background_padding=[6, 3])
    try:
        view = pdk.data_utils.compute_view(m[["lon", "lat"]].values.tolist(), 0.6)
    except Exception:
        view = pdk.ViewState(latitude=m["lat"].mean(), longitude=m["lon"].mean(), zoom=12)
    style = SATELLITE_STYLE if basemap == "Satellite" else pdk.map_styles.CARTO_LIGHT
    st.pydeck_chart(pdk.Deck(layers=[glow, dots, labels], map_provider="carto", map_style=style, initial_view_state=view,
                             tooltip={"text": "{Purok}\nResponses: {n}\nAwareness: {aw}\nLevel: {Awareness level}\nSeminar priority: {prio}"}),
                    use_container_width=True, height=560)
    st.markdown("<div style='height:12px;width:300px;border-radius:6px;background:linear-gradient(90deg,rgb(0,200,0) 0%,rgb(130,225,0) 30%,rgb(255,230,0) 55%,rgb(255,140,0) 80%,rgb(255,0,0) 100%)'></div>"
                "<div style='display:flex;justify-content:space-between;width:300px;font-size:12px'><span>Highest awareness</span><span>Lowest awareness</span></div>",
                unsafe_allow_html=True)
    st.caption("Imagery © Esri, Maxar, Earthstar Geographics" if basemap == "Satellite" else "© OpenStreetMap contributors © CARTO")

    st.markdown("### Seminar priority: lowest awareness first")
    sem = t.sort_values("Awareness")[["Seminar priority", "Respondents", "Awareness", "Awareness (%)", "Awareness level"]].copy()
    sem["What it means"] = sem["Awareness level"].map(LEVEL_MEANING)
    st.dataframe(sem.round(2), use_container_width=True)
    with st.expander("Interpretation scale"):
        st.dataframe(pd.DataFrame([{"Mean score": f"{lo:.2f} - {min(hi, 5.0):.2f}", "Level": lab} for lo, hi, lab in LEVEL_BANDS]),
                     hide_index=True, use_container_width=True)

    st.markdown("### Participation readiness by purok")
    rank = t.sort_values("Readiness", ascending=False)[["Rank", "Respondents", "Readiness", "Readiness (%)", "Readiness level", "Likely to participate (%)"]]
    st.dataframe(rank.round(2), use_container_width=True)
    st.download_button("Download purok scores (CSV)", t.round(3).to_csv().encode(), "amws_purok_scores.csv", "text/csv")
