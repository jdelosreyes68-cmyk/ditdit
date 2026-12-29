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

TOPICS = ["Sanctuary status", "Ecological importance", "Conservation programs", "Environmental laws", "Official information"]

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


def topic_agreement(ctx):
    """% of respondents per purok who agree (4-5) with each awareness statement Q6-10."""
    n = ctx["numeric"]; df = ctx["df"]; pc = ctx["purok_col"]
    cols = {}
    for name, c in zip(TOPICS, ctx["q6_10"]):
        agree = (n[c] >= 4).astype(float).where(n[c].notna())
        cols[name] = agree.groupby(df[pc]).mean() * 100
    return pd.DataFrame(cols)


def render(ctx):
    st.subheader("Purok Awareness Map")
    t = purok_table(ctx)
    if t is None:
        st.warning("No purok column was found. Upload the workbook whose item 5 lists the puroks of Barangay San Marcos.")
        return
    # Priority = purok with the largest share of respondents whose awareness is below High (ties: lower average first)
    order = t.sort_values(["Below High (%)", "Awareness"], ascending=[False, True]).index
    t["Seminar priority"] = [order.get_loc(p) + 1 for p in t.index]
    agree = topic_agreement(ctx).reindex(t.index)

    mode = st.selectbox("Heat map shows", ["Overall: respondents below High awareness"] + TOPICS)
    basemap = st.radio("Basemap", ["Satellite", "Street map"], horizontal=True)

    m = t.reset_index()
    m = m[m["Purok"].isin(PUROK_COORDS)].copy()
    m["lat"] = m["Purok"].map(lambda p: PUROK_COORDS[p][0])
    m["lon"] = m["Purok"].map(lambda p: PUROK_COORDS[p][1])
    m["n"] = m["Respondents"].astype(int)
    m["lvl"] = m["Awareness level"]
    m["aw"] = m.apply(lambda r: f"{r['Awareness']:.2f} / 5 ({r['Awareness (%)']:.1f}%)", axis=1)
    m["below"] = m.apply(lambda r: f"{int(r['Below High (n)'])} of {int(r['Respondents'])} ({r['Below High (%)']:.0f}%)", axis=1)
    if mode.startswith("Overall"):
        m["gap"] = m["Below High (%)"]
        m["label"] = m.apply(lambda r: f"{r['Purok']}\n{r['n']} responses\navg {r['lvl']} ({r['Awareness (%)']:.0f}%)\n{r['Below High (%)']:.0f}% below High", axis=1)
        card = "Hold seminar here first"
    else:
        m["agree"] = m["Purok"].map(agree[mode])
        m["gap"] = 100 - m["agree"]
        m["label"] = m.apply(lambda r: f"{r['Purok']}\n{r['n']} responses\n{mode}: {r['agree']:.0f}% agree", axis=1)
        card = f"Weakest on: {mode}"
    m["prio"] = m["gap"].rank(ascending=False, method="min").astype(int)
    top = m.loc[m["gap"].idxmax()]

    a, b, c = st.columns(3)
    a.metric(card, top["Purok"], f"{top['gap']:.0f}% " + ("below High" if mode.startswith("Overall") else "do not agree"), delta_color="off")
    b.metric(f"Responses in {top['Purok']}", int(top["n"]))
    c.metric("Total responses", int(t["Respondents"].sum()))

    shade = (m["gap"].rank() - 1) / max(len(m) - 1, 1)  # 1 = largest gap
    m["w"] = 0.15 + 0.85 * shade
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
                             tooltip={"text": "{Purok}\nResponses: {n}\nAverage awareness: {aw}\nAverage level: {lvl}\nBelow High: {below}\nPriority: {prio}"}),
                    use_container_width=True, height=640)
    st.markdown("<div style='height:12px;width:300px;border-radius:6px;background:linear-gradient(90deg,rgb(0,200,0) 0%,rgb(130,225,0) 30%,rgb(255,230,0) 55%,rgb(255,140,0) 80%,rgb(255,0,0) 100%)'></div>"
                "<div style='display:flex;justify-content:space-between;width:300px;font-size:12px'><span>Smallest gap</span><span>Largest gap</span></div>",
                unsafe_allow_html=True)
    st.caption("Imagery © Esri, Maxar, Earthstar Geographics" if basemap == "Satellite" else "© OpenStreetMap contributors © CARTO")

    st.markdown("### Where to hold the awareness campaign")
    first = list(order[:3])
    st.success("Start with " + ", then ".join(first[:2]) + (f", and {first[2]} third." if len(first) > 2 else "."))
    rows = []
    for p in first:
        weak = agree.loc[p].sort_values().index[:2]
        rows.append({"Priority": int(t.loc[p, "Seminar priority"]), "Purok": p, "Responses": int(t.loc[p, "Respondents"]),
                     "Below High": f"{int(t.loc[p, 'Below High (n)'])} ({t.loc[p, 'Below High (%)']:.0f}%)",
                     "Cover first": ", ".join(f"{w} ({agree.loc[p, w]:.0f}% agree)" for w in weak)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("**Share of respondents who agree, by topic**")
    grid = agree.loc[order]
    st.dataframe(grid.style.background_gradient(cmap="RdYlGn", axis=None, vmin=35, vmax=90).format("{:.0f}%"), use_container_width=True)

    st.markdown("### Seminar priority: most respondents below High awareness first")
    sem = t.sort_values("Seminar priority")[["Seminar priority", "Respondents", "Below High (n)", "Below High (%)", "Awareness", "Awareness (%)", "Awareness level"]].copy()
    sem["What it means"] = sem["Awareness level"].map(LEVEL_MEANING)
    st.dataframe(sem.round(2), use_container_width=True)
    with st.expander("Interpretation scale"):
        st.dataframe(pd.DataFrame([{"Mean score": f"{lo:.2f} - {min(hi, 5.0):.2f}", "Level": lab} for lo, hi, lab in LEVEL_BANDS]),
                     hide_index=True, use_container_width=True)

    st.markdown("### Participation readiness by purok")
    rank = t.sort_values("Readiness", ascending=False)[["Rank", "Respondents", "Readiness", "Readiness (%)", "Readiness level", "Likely to participate (%)"]]
    st.dataframe(rank.round(2), use_container_width=True)
    st.download_button("Download purok scores (CSV)", t.round(3).to_csv().encode(), "amws_purok_scores.csv", "text/csv")
