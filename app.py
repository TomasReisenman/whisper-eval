"""Dashboard Streamlit – TP NLP: pérdida en intención y entidades, referencia (A) vs Whisper (B).
Ejecutar:  streamlit run app.py   (con dashboard_data.csv en la misma carpeta)
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score

st.set_page_config(page_title="Speech-MASSIVE: referencia vs Whisper", layout="wide")
CA, CB = "#2a9d8f", "#e76f51"  # A = referencia, B = Whisper

# ----------------------------------------------------------------------------
# Resultados de TEST (conclusiones_test.md, corrida única con umbrales de validation)
# ----------------------------------------------------------------------------
N_TEST, WER_G, WER_M, PCT_SIN_ERROR = 2974, 10.6, 11.7, 65.5
MAIN = pd.DataFrame(
    [
        ("Baseline", "Intención: accuracy", 0.832, 0.793),
        ("Baseline", "Intención: macro-F1", 0.811, 0.758),
        ("Baseline", "Escenario: accuracy", 0.886, 0.854),
        ("Baseline", "Entidades: F1 de pares", 0.638, 0.573),
        ("BERT", "Intención: accuracy", 0.870, 0.812),
        ("BERT", "Intención: macro-F1", 0.796, 0.737),
        ("BERT", "Escenario: accuracy", 0.915, 0.868),
        ("BERT", "Entidades: F1 de pares", 0.709, 0.578),
    ],
    columns=["Modelo", "Métrica", "A (referencia)", "B (Whisper)"],
)
MAIN["Pérdida (pts)"] = ((MAIN["A (referencia)"] - MAIN["B (Whisper)"]) * 100).round(1)
MAIN["Pérdida relativa (%)"] = ((1 - MAIN["B (Whisper)"] / MAIN["A (referencia)"]) * 100).round(1)

PR = pd.DataFrame(
    [
        ("Baseline", "Precisión", 0.703, 0.666),
        ("Baseline", "Recall", 0.583, 0.502),
        ("BERT", "Precisión", 0.688, 0.576),
        ("BERT", "Recall", 0.732, 0.580),
    ],
    columns=["Modelo", "Métrica", "A", "B"],
)
DECOMP = pd.DataFrame(
    [("Baseline", 4.8, 1.7), ("BERT", 5.7, 7.4)],
    columns=["Modelo", "Detección (tipo)", "Valor"],
)
TYPE_F1 = pd.DataFrame(
    [("Baseline", 0.743, 0.695, 0.105, 0.123), ("BERT", 0.816, 0.759, 0.107, 0.181)],
    columns=["Modelo", "F1 tipo A", "F1 tipo B", "Brecha tipo−par A", "Brecha tipo−par B"],
)
FLAG = pd.DataFrame(
    [
        ("Baseline", 0.353, 9.8, 13.4, 0.658, 0.137, 43),
        ("BERT", 0.638, 10.8, 15.4, 0.636, 0.106, 52),
    ],
    columns=["Modelo", "Umbral", "% marcado A", "% marcado B",
             "Error intención marcados (B)", "Error intención aceptados (B)", "% errores cubiertos"],
)
ENT_FLAG = pd.DataFrame(
    [("Baseline", "A", 0.191), ("Baseline", "B", 0.201), ("BERT", "A", 0.193), ("BERT", "B", 0.191)],
    columns=["Modelo", "Condición", "Dif. error entidades (marcados − aceptados)"],
)
VAL_VS_TEST = pd.DataFrame(
    [
        ("Ventaja BERT en entidades, A (pts)", 7.6, 7.1),
        ("Ventaja BERT en entidades, B (pts)", 1.1, 0.6),
        ("Pérdida entidades baseline (pts)", 5.3, 6.5),
        ("Pérdida entidades BERT (pts)", 11.7, 13.1),
        ("WER global (%)", 7.4, 10.6),
    ],
    columns=["Indicador", "validation", "test"],
)


def bars(df, x, ycols, names=("A (referencia)", "B (Whisper)"), fmt=".3f", height=380, **kw):
    xv = df[x] if isinstance(x, str) else x
    fig = go.Figure()
    for col, nm, color in zip(ycols, names, (CA, CB)):
        fig.add_bar(x=xv, y=df[col], name=nm, marker_color=color, text=df[col], texttemplate=f"%{{text:{fmt}}}")
    fig.update_layout(barmode="group", height=height, margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.1), **kw)
    return fig


# ----------------------------------------------------------------------------
# Datos fila a fila (validation, BERT)
# ----------------------------------------------------------------------------
@st.cache_data
def load(src):
    d = pd.read_csv(src)
    for c in ("entidades_reales", "entidades_pred_A", "entidades_pred_B"):
        d[c] = d[c].apply(lambda s: [tuple(x) for x in json.loads(s)])
    d["ok_int_A"] = d.intencion_real == d.intencion_pred_A
    d["ok_int_B"] = d.intencion_real == d.intencion_pred_B
    d["ok_esc_A"] = d.escenario_real == d.escenario_pred_A
    d["ok_esc_B"] = d.escenario_real == d.escenario_pred_B
    return d


def prf(d, col):
    tp = fp = fn = 0
    for g, p in zip(d.entidades_reales, d[col]):
        cg, cp = Counter(g), Counter(p)
        c = sum((cg & cp).values())
        tp += c; fp += sum(cp.values()) - c; fn += sum(cg.values()) - c
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    return P, R, (2 * P * R / (P + R) if P + R else 0)


def val_metrics(d):
    rows = []
    for cond, s in (("A (referencia)", "A"), ("B (Whisper)", "B")):
        rows.append(dict(
            Condición=cond,
            **{
                "Intención: accuracy": d[f"ok_int_{s}"].mean(),
                "Intención: macro-F1": f1_score(d.intencion_real, d[f"intencion_pred_{s}"], average="macro"),
                "Escenario: accuracy": d[f"ok_esc_{s}"].mean(),
                "Entidades: F1 de pares": prf(d, f"entidades_pred_{s}")[2],
            },
        ))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
st.title("Speech-MASSIVE es-ES: ¿cuánto se pierde con Whisper?")
st.caption("A = texto de referencia · B = transcripción de Whisper-small · mismas frases, mismos modelos (baseline y BERT)")

tabs = st.tabs(["Resumen (test)", "BERT vs baseline", "Entidades", "Baja confianza",
                "Validation vs test", "Explorar casos (validation)", "Cautelas"])

# ---- 1. Resumen -------------------------------------------------------------
with tabs[0]:
    st.markdown(f"**Test:** {N_TEST} frases emparejadas · 85 hablantes sin solape con validation · ejecutado una sola vez con umbral fijado en validation.")
    c = st.columns(4)
    c[0].metric("WER global (Whisper-small)", f"{WER_G} %", help=f"WER medio por audio {WER_M} %")
    c[1].metric("Audios sin ningún error", f"{PCT_SIN_ERROR} %")
    c[2].metric("Intención BERT (A → B)", "0.870 → 0.812", "−5.8 pts", delta_color="inverse")
    c[3].metric("Entidades BERT F1 (A → B)", "0.709 → 0.578", "−13.1 pts", delta_color="inverse")

    model = st.radio("Modelo", ["Baseline", "BERT"], horizontal=True)
    sub = MAIN[MAIN.Modelo == model]
    st.plotly_chart(bars(sub, "Métrica", ["A (referencia)", "B (Whisper)"], yaxis_range=[0, 1]), width="stretch")

    l, r = st.columns(2)
    with l:
        loss = MAIN.copy()
        fig = px.bar(loss, x="Métrica", y="Pérdida (pts)", color="Modelo", barmode="group", text="Pérdida (pts)",
                     color_discrete_map={"Baseline": "#6c757d", "BERT": "#264653"}, title="Pérdida A − B (puntos)")
        fig.update_layout(height=360, margin=dict(t=40, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")
    with r:
        fig = px.bar(loss, x="Métrica", y="Pérdida relativa (%)", color="Modelo", barmode="group", text="Pérdida relativa (%)",
                     color_discrete_map={"Baseline": "#6c757d", "BERT": "#264653"}, title="Pérdida relativa (%)")
        fig.update_layout(height=360, margin=dict(t=40, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")

    st.dataframe(MAIN, hide_index=True, width="stretch")
    st.success(
        "**Respuesta:** pasar de texto de referencia a Whisper cuesta **4–6 pts de accuracy en intención** (se conserva ~80 %) "
        "y **6.5–13 pts de F1 en entidades**. El escenario pierde menos (3.2–4.6 pts) porque es una clase más gruesa."
    )

# ---- 2. BERT vs baseline ----------------------------------------------------
with tabs[1]:
    st.subheader("Condición A y B por modelo")
    piv = MAIN.pivot(index="Métrica", columns="Modelo", values=["A (referencia)", "B (Whisper)"])
    fig = go.Figure()
    for cond, dash in (("A (referencia)", None), ("B (Whisper)", "dot")):
        for m, col in (("Baseline", "#6c757d"), ("BERT", "#264653")):
            fig.add_bar(x=piv.index, y=piv[(cond, m)], name=f"{m} – {cond[0]}", marker_color=col,
                        marker_pattern_shape="" if cond.startswith("A") else "/")
    fig.update_layout(barmode="group", height=420, yaxis_range=[0.5, 1], margin=dict(t=20), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "- **Accuracy de intención:** BERT es mejor (+3.8 pts en A, +2.0 en B), pero el **macro-F1 del baseline es mayor** en ambas condiciones "
        "(BERT −1.5 en A, −2.1 en B): BERT rinde peor en clases chicas.\n"
        "- **Robustez:** el baseline pierde menos con Whisper (3.9 vs 5.8 pts de accuracy; 6.5 vs 13.1 de F1 de entidades).\n"
        "- **Entidades:** BERT gana sobre texto limpio (+7.1 pts) pero con Whisper la ventaja casi desaparece (**+0.6 pts**)."
    )
    adv = pd.DataFrame({"Condición": ["A (referencia)", "B (Whisper)"], "Ventaja de BERT en F1 de entidades (pts)": [7.1, 0.6]})
    fig = px.bar(adv, x="Condición", y="Ventaja de BERT en F1 de entidades (pts)", text="Ventaja de BERT en F1 de entidades (pts)",
                 color="Condición", color_discrete_sequence=[CA, CB])
    fig.update_layout(height=320, showlegend=False, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

# ---- 3. Entidades -----------------------------------------------------------
with tabs[2]:
    st.subheader("Dónde se pierde en entidades")
    l, r = st.columns(2)
    with l:
        fig = go.Figure()
        fig.add_bar(x=DECOMP.Modelo, y=DECOMP["Detección (tipo)"], name="Detección (tipo)", marker_color="#8ab17d",
                    text=DECOMP["Detección (tipo)"], texttemplate="%{text} pts")
        fig.add_bar(x=DECOMP.Modelo, y=DECOMP["Valor"], name="Valor equivocado", marker_color="#e9c46a",
                    text=DECOMP["Valor"], texttemplate="%{text} pts")
        fig.update_layout(barmode="stack", height=400, title="Pérdida de F1 de pares (A − B), en puntos", margin=dict(t=50),
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
    with r:
        PR["Modelo/Métrica"] = PR.Modelo + " · " + PR.Métrica
        st.plotly_chart(bars(PR, "Modelo/Métrica", ["A", "B"], yaxis_range=[0, 1], height=400,
                             title="Precisión y recall de pares"), width="stretch")
    st.markdown(
        "- **Baseline:** pérdida sobre todo de **detección** (4.8 de 6.5 pts). Es conservador: precisión estable (−3.8 pts), recall cae 8.1 — "
        "si la palabra no está en el diccionario, no extrae nada.\n"
        "- **BERT:** 5.7 pts de detección y **7.4 de valor** (la entidad se detecta pero con otro valor). Cae precisión (−11.2) y recall (−15.1). "
        "Con Whisper queda con menor precisión que el baseline (0.576 vs 0.666) y mayor recall (0.580 vs 0.502).\n"
        "- *Hipótesis (pendiente de verificar con casos):* Whisper altera una palabra dentro de una hora, fecha o nombre propio y BERT extrae el tramo erróneo."
    )
    st.dataframe(TYPE_F1, hide_index=True, width="stretch")
    st.caption("Medida aproximada: el F1 de tipo compara solo tipos, sin posición.")

# ---- 4. Baja confianza ------------------------------------------------------
with tabs[3]:
    st.subheader("La duda del clasificador anticipa sus errores de intención")
    st.caption("Umbrales fijados en validation (A, FLAG_RATE = 10 %): baseline 0.353 · BERT 0.638 de probabilidad máxima.")
    l, r = st.columns(2)
    with l:
        fig = bars(FLAG, "Modelo", ["% marcado A", "% marcado B"], fmt=".1f", height=360, title="% de frases marcadas como baja confianza")
        st.plotly_chart(fig, width="stretch")
    with r:
        fig = bars(FLAG, "Modelo", ["Error intención marcados (B)", "Error intención aceptados (B)"],
                   names=("Marcados", "Aceptados"), height=360, title="Error de intención con Whisper (B)")
        fig.data[0].marker.color, fig.data[1].marker.color = "#c1121f", "#457b9d"
        st.plotly_chart(fig, width="stretch")
    c = st.columns(2)
    c[0].metric("BERT: errores de intención en marcados (B)", "52 %", "revisando el 15.4 % de las frases")
    c[1].metric("Baseline: errores de intención en marcados (B)", "43 %", "revisando el 13.4 % de las frases")
    st.markdown("Para **entidades** la señal es más débil (la confianza es la de la intención, no la de los slots):")
    fig = px.bar(ENT_FLAG, x="Modelo", y="Dif. error entidades (marcados − aceptados)", color="Condición", barmode="group",
                 text="Dif. error entidades (marcados − aceptados)", color_discrete_map={"A": CA, "B": CB})
    fig.update_layout(height=320, yaxis_range=[0, 0.6], margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Diferencia de error: ~0.19–0.20 en entidades vs >0.5 en intención. No es detección fuera de dominio ni escalamiento.")
    st.dataframe(FLAG, hide_index=True, width="stretch")

# ---- 5. Validation vs test --------------------------------------------------
with tabs[4]:
    st.subheader("Mismo patrón en validation y test")
    fig = bars(VAL_VS_TEST, "Indicador", ["validation", "test"], names=("validation", "test"), fmt=".1f", height=400)
    fig.data[0].marker.color, fig.data[1].marker.color = "#adb5bd", "#264653"
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "- **Mayor pérdida en test**, coherente con WER más alto (10.6 % vs 7.4 %): inserciones 2.3 % vs 0.8 %; sustituciones 6.7 % vs 5.5 %.\n"
        "- **Validation era apenas optimista:** accuracy de intención en A del baseline baja de 0.843 a 0.832; la de BERT sube de 0.865 a 0.870.\n"
        "- **Filtración con train (152 frases de test):** al excluirlas, los niveles bajan 0.5–0.8 pts pero la pérdida A − B casi no cambia (3.9 baseline, 5.8 BERT).\n"
        "- **Formato de entrada (solo validation):** transcripción normalizada vs cruda cambia las métricas <1.3 pts; la conclusión no depende de `WHISPER_INPUT`."
    )

# ---- 6. Explorar casos ------------------------------------------------------
with tabs[5]:
    csv = Path(__file__).with_name("dashboard_data.csv")
    src = csv if csv.exists() else st.file_uploader("Cargá dashboard_data.csv", type="csv")
    if src is None:
        st.info("Falta dashboard_data.csv.")
    else:
        d = load(src)
        st.caption(f"Datos fila a fila: **{d.split.iloc[0]}**, modelo **{d.modelo.iloc[0]}**, n = {len(d)}. "
                   "Las métricas de esta pestaña salen de estos datos (no de test).")
        vm = val_metrics(d)
        mm = vm.melt(id_vars="Condición", var_name="Métrica", value_name="valor")
        fig = px.bar(mm, x="Métrica", y="valor", color="Condición", barmode="group", text="valor",
                     color_discrete_map={"A (referencia)": CA, "B (Whisper)": CB})
        fig.update_traces(texttemplate="%{text:.3f}")
        fig.update_layout(height=340, yaxis_range=[0, 1], margin=dict(t=10), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")

        l, r = st.columns(2)
        with l:
            # rendimiento por nivel de WER
            d["WER (bucket)"] = pd.cut(d.wer, [-0.01, 0, 0.1, 0.25, 0.5, 10],
                                       labels=["0 (sin error)", "0–10 %", "10–25 %", "25–50 %", ">50 %"])
            g = d.groupby("WER (bucket)", observed=True).agg(n=("id", "size"), acc_A=("ok_int_A", "mean"), acc_B=("ok_int_B", "mean")).reset_index()
            fig = bars(g, "WER (bucket)", ["acc_A", "acc_B"], height=360, title="Accuracy de intención según WER de la frase",
                       yaxis_range=[0, 1])
            st.plotly_chart(fig, width="stretch")
            st.dataframe(g.rename(columns={"n": "frases", "acc_A": "acc A", "acc_B": "acc B"}), hide_index=True, width="stretch")
        with r:
            fig = go.Figure()
            fig.add_histogram(x=d.confianza_A, name="A (referencia)", marker_color=CA, opacity=0.65, nbinsx=30)
            fig.add_histogram(x=d.confianza_B, name="B (Whisper)", marker_color=CB, opacity=0.65, nbinsx=30)
            fig.update_layout(barmode="overlay", height=360, title="Confianza (prob. máxima de intención)",
                              margin=dict(t=50), legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch")
            for s in "AB":
                f = d[f"baja_confianza_{s}"]
                st.write(f"**{s}:** marcadas {f.mean():.1%} · error de intención marcadas {1 - d.loc[f, f'ok_int_{s}'].mean():.1%} "
                         f"vs aceptadas {1 - d.loc[~f, f'ok_int_{s}'].mean():.1%}")

        st.subheader("Intenciones que más pierden")
        pi = d.groupby("intencion_real").agg(n=("id", "size"), acc_A=("ok_int_A", "mean"), acc_B=("ok_int_B", "mean")).reset_index()
        pi["pérdida (pts)"] = ((pi.acc_A - pi.acc_B) * 100).round(1)
        minn = st.slider("Mínimo de frases por intención", 1, 30, 8)
        st.dataframe(pi[pi.n >= minn].sort_values("pérdida (pts)", ascending=False).head(15), hide_index=True, width="stretch")

        st.subheader("Casos")
        modo = st.selectbox("Filtro", ["Intención: A acierta, B falla (efecto Whisper)", "Intención: A falla, B acierta",
                                       "Entidades distintas entre A y B", "Solo con errores de WER", "Todas"])
        wmin = st.slider("WER mínimo", 0.0, 1.0, 0.0, 0.05)
        v = d[d.wer >= wmin]
        if modo.startswith("Intención: A acierta"): v = v[v.ok_int_A & ~v.ok_int_B]
        elif modo.startswith("Intención: A falla"): v = v[~v.ok_int_A & v.ok_int_B]
        elif modo.startswith("Entidades"): v = v[v.entidades_pred_A.apply(sorted) != v.entidades_pred_B.apply(sorted)]
        elif modo.startswith("Solo"): v = v[v.wer > 0]
        st.write(f"{len(v)} casos")
        show = v[["texto_referencia", "texto_whisper", "wer", "intencion_real", "intencion_pred_A", "intencion_pred_B",
                  "entidades_reales", "entidades_pred_A", "entidades_pred_B", "confianza_A", "confianza_B"]].copy()
        for c in ("entidades_reales", "entidades_pred_A", "entidades_pred_B"):
            show[c] = show[c].astype(str)
        st.dataframe(show.sort_values("wer", ascending=False), hide_index=True, width="stretch")

# ---- 7. Cautelas ------------------------------------------------------------
with tabs[6]:
    st.subheader("Cautelas")
    st.markdown(
        "- **Una sola semilla** y **un solo tamaño de Whisper** (small). El error estándar de la accuracy en test es ~0.7 pts: diferencias de 1–2 pts "
        "entre modelos requieren intervalo de confianza o prueba pareada (McNemar / bootstrap). Las pérdidas A − B (4–13 pts) son bastante mayores.\n"
        "- **Habla leída y limpia:** en habla espontánea o con ruido las pérdidas serían mayores; el WER es optimista.\n"
        "- **Metadatos:** 26 frases de test (y 9 de validation) con `is_validated = False`, no filtradas.\n"
        "- **Análisis cualitativo** (casos, grupos por hablante, `slot_method`) solo en validation; los grupos son chicos.\n"
        "- **Mecanismo de pérdida de BERT** (valores equivocados): hipótesis respaldada por el F1 solo de tipo; confirmar con los casos."
    )
