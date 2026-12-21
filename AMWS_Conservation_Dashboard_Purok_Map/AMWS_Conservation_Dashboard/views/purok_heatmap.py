import streamlit as st
import pandas as pd
import pydeck as pdk
from utils.purok import purok_table, purok_map_data
from utils.scoring import awareness_level, mean_percent, LEVEL_MEANING, LEVEL_BANDS

# Weather-radar scale: blue (lowest) -> cyan -> green -> yellow -> orange -> red -> purple (highest)
RADAR = [(0.0, (0, 120, 255)), (0.2, (0, 200, 255)), (0.4, (0, 190, 70)), (0.6, (255, 230, 0)),
         (0.8, (255, 120, 0)), (0.9, (230, 0, 0)), (1.0, (170, 0, 200))]


# Glow colors (low -> high density), soft edges like a radar echo
GLOW = [[0, 120, 255, 40], [0, 200, 255, 120], [0, 190, 70, 170], [255, 230, 0, 200],
        [255, 120, 0, 225], [230, 0, 0, 240], [170, 0, 200, 255]]


def radar_color(w):
    for (a, ca), (b, cb) in zip(RADAR, RADAR[1:]):
        if w <= b:
            f = (w - a) / (b - a)
            return [int(ca[i] + (cb[i] - ca[i]) * f) for i in range(3)]
    return list(RADAR[-1][1])


def render(ctx):
    st.subheader("Purok Participation Map")
    t = purok_table(ctx)
    if t is None:
        st.warning("No purok column was found. Upload the workbook whose item 5 lists Purok 1-10 (Barangay San Marcos).")
        return
    top = t["Readiness"].idxmax()
    a, b = st.columns(2)
    a.metric("Highest participation", top, f"{t.loc[top, 'Readiness (%)']:.1f}%", delta_color="off")
    b.metric("Respondents", int(t["Respondents"].sum()))

    m = purok_map_data(t)
    shade = (t["Readiness"].rank() - 1) / max(len(t) - 1, 1)
    rgb = m["purok"].map(lambda p: radar_color(shade[p]))
    m["r"], m["g"], m["b"] = rgb.str[0], rgb.str[1], rgb.str[2]
    m["t"] = ((0.299 * m["r"] + 0.587 * m["g"] + 0.114 * m["b"]) < 150).map({True: 255, False: 0})
    m["w"] = 0.15 + 0.85 * m["purok"].map(lambda p: shade[p])
    glow = pdk.Layer("HeatmapLayer", data=m, get_position="[lon, lat]", get_weight="w", radius_pixels=34,
                     intensity=1.6, threshold=0.02, color_range=GLOW, opacity=0.95, aggregation='"SUM"', pickable=False)
    circles = pdk.Layer("ScatterplotLayer", data=m, get_position="[lon, lat]", get_fill_color="[r, g, b, 255]", get_radius=170,
                        stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=True)
    labels = pdk.Layer("TextLayer", data=m, get_position="[lon, lat]", get_text="purok", get_size=13, get_color="[t, t, t, 255]")
    st.pydeck_chart(pdk.Deck(layers=[glow, circles, labels], map_provider="carto", map_style=pdk.map_styles.CARTO_LIGHT,
                             initial_view_state=pdk.ViewState(latitude=8.205, longitude=125.93, zoom=12),
                             tooltip={"text": "{purok}\nReadiness: {score}\nRespondents: {n}"}), use_container_width=True)
    st.markdown("<div style='height:12px;width:260px;border-radius:6px;background:linear-gradient(90deg,rgb(0,120,255) 0%,rgb(0,200,255) 20%,rgb(0,190,70) 40%,rgb(255,230,0) 60%,rgb(255,120,0) 80%,rgb(230,0,0) 90%,rgb(170,0,200) 100%)'></div>"
                "<div style='display:flex;justify-content:space-between;width:260px;font-size:12px'><span>Lower</span><span>Higher participation</span></div>",
                unsafe_allow_html=True)
    st.caption("Basemap: CARTO Positron, © OpenStreetMap contributors © CARTO")

    st.markdown("### Ranking: who will most likely provide conservation support")
    rank = t.sort_values("Readiness", ascending=False)[["Rank", "Respondents", "Readiness", "Readiness (%)", "Readiness level", "Likely to participate (%)"]]
    st.dataframe(rank.round(2), use_container_width=True)

    st.markdown("### Interpretation of awareness level by purok")
    interp = t[["Respondents", "Awareness", "Awareness (%)", "Awareness level"]].copy()
    interp["What it means"] = interp["Awareness level"].map(LEVEL_MEANING)
    st.dataframe(interp.round(2), use_container_width=True)
    scale = pd.DataFrame([{"Mean score": f"{lo:.2f} - {min(hi, 5.0):.2f}", "Level": lab} for lo, hi, lab in LEVEL_BANDS])
    with st.expander("Interpretation scale"):
        st.dataframe(scale, hide_index=True, use_container_width=True)

    st.download_button("Download purok scores (CSV)", t.round(3).to_csv().encode(), "amws_purok_scores.csv", "text/csv")
