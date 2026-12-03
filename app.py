"""Dashboard Streamlit – TP NLP: pérdida en intención y entidades, referencia (A) vs Whisper (B).
Ejecutar:  streamlit run app.py
Espera data/dashboard_bert.csv y data/dashboard_baseline.csv al lado de app.py.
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
# Datos fila a fila: carpeta data/ al lado de app.py
# ----------------------------------------------------------------------------
DATA = Path(__file__).parent / "data"
FILES = {"BERT": DATA / "dashboard_bert.csv", "Baseline": DATA / "dashboard_baseline.csv"}
AGE_BINS, AGE_LAB = [0, 24, 29, 34, 200], ["18–24", "25–29", "30–34", "35+"]
MCOL = {"BERT": "#264653", "Baseline": "#6c757d"}


@st.cache_data
def load(path):
    d = pd.read_csv(path)
    for c in ("entidades_reales", "entidades_pred_A", "entidades_pred_B"):
        d[c] = d[c].apply(lambda s: [tuple(x) for x in json.loads(s)])
    d["edad_n"] = pd.to_numeric(d.edad, errors="coerce")
    d["grupo_edad"] = pd.cut(d.edad_n, AGE_BINS, labels=AGE_LAB).astype(object).fillna("Sin dato")
    d["sexo"] = d.sexo.replace({"Unidentified": "Sin dato"})
    for s in "AB":
        d[f"ok_int_{s}"] = d.intencion_real == d[f"intencion_pred_{s}"]
        d[f"ok_esc_{s}"] = d.escenario_real == d[f"escenario_pred_{s}"]
    d["n_ref"] = d.entidades_reales.apply(len)
    d["n_palabras"] = d.texto_referencia.str.split().str.len()
    for s in "AB":
        pr = d[f"entidades_pred_{s}"]
        d[f"falt_par_{s}"] = [sum((Counter(r) - Counter(p)).values()) for r, p in zip(d.entidades_reales, pr)]
        d[f"falt_tipo_{s}"] = [sum((Counter(t for t, _ in r) - Counter(t for t, _ in p)).values())
                               for r, p in zip(d.entidades_reales, pr)]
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
        rows.append({"Condición": cond,
                     "Intención: accuracy": d[f"ok_int_{s}"].mean(),
                     "Intención: macro-F1": f1_score(d.intencion_real, d[f"intencion_pred_{s}"], average="macro"),
                     "Escenario: accuracy": d[f"ok_esc_{s}"].mean(),
                     "Entidades: F1 de pares": prf(d, f"entidades_pred_{s}")[2]})
    return pd.DataFrame(rows)


def pct(a, b):
    return 100 * a / b if b else float("nan")


def kpi_faltantes(d):
    """Faltantes por par, por tipo y brecha (par − tipo), por condición."""
    n = d.n_ref.sum()
    out = {}
    for s in "AB":
        fp_, ft_ = pct(d[f"falt_par_{s}"].sum(), n), pct(d[f"falt_tipo_{s}"].sum(), n)
        out[s] = dict(par=fp_, tipo=ft_, brecha=fp_ - ft_)
    return out


st.title("Speech-MASSIVE es-ES: ¿cuánto se pierde con Whisper?")
st.caption("A = texto de referencia · B = transcripción de Whisper-small · mismas frases, mismos modelos (baseline y BERT)")

missing = [p.name for p in FILES.values() if not p.exists()]
if missing:
    st.error(f"Faltan archivos en `{DATA}`: {', '.join(missing)}")
    st.stop()
RAW = {m: load(p) for m, p in FILES.items()}

# ---- Filtros (barra lateral) --------------------------------------------------
sb = st.sidebar
sb.header("Filtros")
split = sb.radio("Split", ["test", "validation"], horizontal=True)
ref = RAW["BERT"][RAW["BERT"].split == split]
esc = sb.multiselect("Escenario", sorted(ref.escenario_real.unique()), default=sorted(ref.escenario_real.unique()))
int_opts = sorted(ref[ref.escenario_real.isin(esc)].intencion_real.unique())
ints = sb.multiselect("Intención", int_opts, default=int_opts)
cond_f = sb.radio("Confianza medida en", ["A (referencia)", "B (Whisper)"], horizontal=True)
conf = sb.slider("Rango de confianza (prob. máxima de intención)", 0.0, 1.0, (0.0, 1.0), 0.01)
wmax = float(RAW["BERT"].wer.max())
wer_r = sb.slider("Rango de WER", 0.0, round(wmax, 2), (0.0, round(wmax, 2)), 0.05)
excl = sb.checkbox("Excluir WER > 1 (posibles alucinaciones de Whisper)")
sexos = sorted(ref.sexo.unique())
sex = sb.multiselect("Sexo", sexos, default=sexos)
grp = sb.multiselect("Edad (grupos)", AGE_LAB + ["Sin dato"], default=AGE_LAB + ["Sin dato"])
amin, amax = int(RAW["BERT"].edad_n.min()), int(RAW["BERT"].edad_n.max())
age = sb.slider("Edad exacta (solo con dato)", amin, amax, (amin, amax))
slots_o = sorted(ref.slot_method.unique())
slots = sb.multiselect("slot_method", slots_o, default=slots_o)


def apply(d):
    m = (d.split == split) & d.escenario_real.isin(esc) & d.intencion_real.isin(ints)
    m &= d["confianza_" + cond_f[0]].between(*conf) & d.wer.between(*wer_r)
    m &= d.sexo.isin(sex) & d.grupo_edad.isin(grp) & d.slot_method.isin(slots)
    m &= d.edad_n.isna() | d.edad_n.between(*age)
    if excl:
        m &= d.wer <= 1
    return d[m]


F = {m: apply(d) for m, d in RAW.items()}
sb.caption(f"Frases seleccionadas: BERT {len(F['BERT'])} · Baseline {len(F['Baseline'])} de {len(ref)}")
sb.caption("`acento` no se usa: solo tiene el valor «Spanish» (o sin dato).")

T = dict(zip(["kpi", "res", "bvb", "ent", "conf", "vt", "casos", "grupos", "caut"], st.tabs(
    ["KPIs (filtrables)", "Resumen (test)", "BERT vs baseline", "Entidades", "Baja confianza",
     "Validation vs test", "Explorar casos", "Grupos", "Cautelas"])))

# ---- KPIs -------------------------------------------------------------------
with T["kpi"]:
    mk = st.radio("Modelo (KPIs 1, 2 y 5)", ["BERT", "Baseline"], horizontal=True)
    d = F[mk]
    if d.empty:
        st.warning("Los filtros no dejan ninguna frase.")
    else:
        c = st.columns(4)
        c[0].metric("Frases", f"{len(d)}")
        c[1].metric("% baja confianza (A → B)", f"{100*d.baja_confianza_A.mean():.1f} → {100*d.baja_confianza_B.mean():.1f}")
        wg = (d.wer * d.n_palabras).sum() / d.n_palabras.sum()
        c[2].metric("WER global / medio por audio", f"{100*wg:.1f} % / {100*d.wer.mean():.1f} %")
        k3 = kpi_faltantes(d)
        c[3].metric("Slots faltantes por par (A → B)", f"{k3['A']['par']:.1f} → {k3['B']['par']:.1f} %")

        # KPI 1
        st.subheader("1. Volumen por escenario")
        v = d.escenario_real.value_counts().rename_axis("Escenario").reset_index(name="Frases")
        v["%"] = (100 * v.Frases / v.Frases.sum()).round(1)
        fig = px.bar(v.sort_values("Frases"), x="Frases", y="Escenario", orientation="h", text="%",
                     color_discrete_sequence=[MCOL[mk]])
        fig.update_traces(texttemplate="%{text}%")
        fig.update_layout(height=max(320, 24 * len(v)), margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        with st.expander("Ficha del KPI 1"):
            st.markdown("- **Fórmula:** frases con `escenario_real` = e.\n- **Denominador (%):** frases seleccionadas por los filtros.\n"
                        "- **Fuente:** `escenario_real` (anotación de MASSIVE).\n- **Faltantes:** el CSV no tiene nulos; no se imputa nada.")

        # KPI 2
        st.subheader("2. Entidades más frecuentes")
        l, r = st.columns([1, 1])
        unidad = l.radio("Unidad", ["Tipo", "Par (tipo, valor)"], horizontal=True)
        topn = r.slider("Cantidad", 5, 25, 12)
        key = (lambda e: e[0]) if unidad == "Tipo" else (lambda e: f"{e[0]}: {e[1]}")
        cnt = {n: Counter(key(e) for ents in d[col] for e in ents)
               for n, col in (("Referencia", "entidades_reales"), ("A (predicción)", "entidades_pred_A"),
                              ("B (Whisper)", "entidades_pred_B"))}
        top = [k for k, _ in cnt["Referencia"].most_common(topn)]
        e2 = pd.DataFrame({n: [cnt[n].get(k, 0) for k in top] for n in cnt}, index=top).iloc[::-1]
        fig = go.Figure()
        for n, col in zip(cnt, ("#adb5bd", CA, CB)):
            fig.add_bar(y=e2.index, x=e2[n], name=n, orientation="h", marker_color=col)
        fig.update_layout(barmode="group", height=max(360, 34 * len(top)), margin=dict(t=10), legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig, width="stretch")
        with st.expander("Ficha del KPI 2"):
            st.markdown("- **Fórmula:** apariciones del tipo (o del par tipo-valor) en la lista de entidades; ranking por la referencia.\n"
                        "- **Denominador:** no hay (conteo absoluto).\n- **Fuente:** `entidades_reales`, `entidades_pred_A`, `entidades_pred_B`.\n"
                        "- **Faltantes:** frases sin entidades aportan 0 apariciones. Para pares, el valor se compara tal como está en el CSV.")

        # KPI 3
        st.subheader("3. % de slots faltantes respecto de la referencia (ambos modelos)")
        rows = []
        for m_, dm in F.items():
            if dm.empty: continue
            k = kpi_faltantes(dm)
            for s, nm in (("A", "A (referencia)"), ("B", "B (Whisper)")):
                rows.append({"Modelo": m_, "Condición": nm, "Pares de referencia": int(dm.n_ref.sum()),
                             "Faltante por par (%)": round(k[s]["par"], 1), "Faltante por tipo (%)": round(k[s]["tipo"], 1),
                             "Brecha de valor (pts)": round(k[s]["brecha"], 1)})
        t3 = pd.DataFrame(rows)
        st.dataframe(t3, hide_index=True, width="stretch")
        t3["x"] = t3.Modelo + " · " + t3.Condición.str[0]
        fig = go.Figure()
        fig.add_bar(x=t3.x, y=t3["Faltante por tipo (%)"], name="No detectado (tipo)", marker_color="#8ab17d")
        fig.add_bar(x=t3.x, y=t3["Brecha de valor (pts)"], name="Detectado con valor equivocado", marker_color="#e9c46a")
        fig.update_layout(barmode="stack", height=360, margin=dict(t=10), yaxis_title="% de pares de referencia faltantes",
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.caption("Alto = detección (la entidad desaparece). La brecha = el tipo aparece pero el valor no coincide.")

        met = st.radio("Desglose por escenario (modelo seleccionado arriba)",
                       ["Faltante por par", "Faltante por tipo", "Brecha de valor"], horizontal=True)
        g = d.groupby("escenario_real").agg(n=("n_ref", "sum"), pA=("falt_par_A", "sum"), pB=("falt_par_B", "sum"),
                                            tA=("falt_tipo_A", "sum"), tB=("falt_tipo_B", "sum"))
        g = g[g.n > 0]
        for s in "AB":
            g[f"par{s}"], g[f"tipo{s}"] = 100 * g[f"p{s}"] / g.n, 100 * g[f"t{s}"] / g.n
            g[f"brecha{s}"] = g[f"par{s}"] - g[f"tipo{s}"]
        k_ = {"Faltante por par": "par", "Faltante por tipo": "tipo", "Brecha de valor": "brecha"}[met]
        g = g.reset_index().sort_values(f"{k_}B")
        st.plotly_chart(bars(g, "escenario_real", [f"{k_}A", f"{k_}B"], fmt=".1f", height=420,
                             yaxis_title="% (pts en brecha)"), width="stretch")
        with st.expander("Ficha del KPI 3"):
            st.markdown(
                "- **Faltante por par:** pares (tipo, valor) de referencia que no aparecen en la predicción ÷ pares de referencia. Es 1 − recall de pares.\n"
                "- **Faltante por tipo:** tipos de referencia que no aparecen en la predicción ÷ pares de referencia (conteo por frase, sin posición).\n"
                "- **Brecha de valor:** faltante por par − faltante por tipo = entidades detectadas con valor equivocado.\n"
                "- **Denominador:** total de entidades de referencia en las frases seleccionadas (las frases sin entidades no suman).\n"
                "- **Fuente:** `entidades_reales` vs `entidades_pred_A` / `entidades_pred_B`.\n"
                "- **Faltantes:** no mide entidades inventadas (precisión). Comparación aproximada para tipos repetidos.")

        # KPI 4
        st.subheader("4. % de baja confianza (pedidos marcados para revisión)")
        rows = []
        for m_, dm in F.items():
            if dm.empty: continue
            for s in "AB":
                f = dm[f"baja_confianza_{s}"]
                rows.append({"Modelo": m_, "Condición": "A (referencia)" if s == "A" else "B (Whisper)",
                             "% marcado": round(100 * f.mean(), 1),
                             "Error de intención, marcados (%)": round(100 * (1 - dm.loc[f, f"ok_int_{s}"].mean()), 1) if f.any() else None,
                             "Error de intención, aceptados (%)": round(100 * (1 - dm.loc[~f, f"ok_int_{s}"].mean()), 1) if (~f).any() else None})
        t4 = pd.DataFrame(rows)
        fig = px.bar(t4, x="Modelo", y="% marcado", color="Condición", barmode="group", text="% marcado",
                     color_discrete_map={"A (referencia)": CA, "B (Whisper)": CB})
        fig.update_layout(height=320, margin=dict(t=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(t4, hide_index=True, width="stretch")
        st.caption("Umbrales fijados en validation: baseline 0.353, BERT 0.638. Solo indica duda del clasificador; no es detección fuera de dominio ni escalamiento.")
        with st.expander("Ficha del KPI 4"):
            st.markdown("- **Fórmula:** frases con `baja_confianza` = True ÷ frases seleccionadas.\n"
                        "- **Denominador:** frases seleccionadas por los filtros (por modelo).\n"
                        "- **Fuente:** `baja_confianza_A/B` (probabilidad máxima de intención por debajo del umbral de validation).\n"
                        "- **Faltantes:** sin nulos. Si no hay frases marcadas o aceptadas, el error se deja vacío.")

        # KPI 5
        st.subheader("5. WER medio por escenario")
        w = d.groupby("escenario_real").agg(n=("wer", "size"), wer=("wer", "mean")).reset_index()
        w["WER medio (%)"] = (100 * w.wer).round(1)
        fig = px.bar(w.sort_values("WER medio (%)"), x="WER medio (%)", y="escenario_real", orientation="h", text="WER medio (%)",
                     color_discrete_sequence=[CB])
        fig.update_layout(height=max(320, 24 * len(w)), margin=dict(t=10), yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{int((d.wer > 1).sum())} frases con WER > 1 (más inserciones que palabras de referencia) inflan el promedio; "
                   "usa «Excluir WER > 1» en la barra lateral para verlo sin ellas.")
        with st.expander("Ficha del KPI 5"):
            st.markdown("- **Fórmula:** promedio del WER por frase en cada escenario (WER medio por audio).\n"
                        "- **Denominador:** frases del escenario dentro de los filtros. El WER global de arriba se pondera por palabras de referencia.\n"
                        "- **Fuente:** `wer` (textos de referencia y Whisper normalizados).\n- **Faltantes:** sin nulos; WER > 1 se conserva salvo que se excluya.")

# ----------------------------------------------------------------------------
# ---- 1. Resumen -------------------------------------------------------------
with T["res"]:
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
with T["bvb"]:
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
with T["ent"]:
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
with T["conf"]:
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
with T["vt"]:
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


# ---- Explorar casos ---------------------------------------------------------
with T["casos"]:
    mc = st.radio("Modelo", ["BERT", "Baseline"], horizontal=True, key="mc")
    d = F[mc].copy()
    st.caption(f"Split **{split}** · modelo **{mc}** · {len(d)} frases tras los filtros de la barra lateral.")
    if d.empty:
        st.warning("Los filtros no dejan ninguna frase.")
    else:
        vm = val_metrics(d)
        mm = vm.melt(id_vars="Condición", var_name="Métrica", value_name="valor")
        fig = px.bar(mm, x="Métrica", y="valor", color="Condición", barmode="group", text="valor",
                     color_discrete_map={"A (referencia)": CA, "B (Whisper)": CB})
        fig.update_traces(texttemplate="%{text:.3f}")
        fig.update_layout(height=340, yaxis_range=[0, 1], margin=dict(t=10), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")

        l, r = st.columns(2)
        with l:
            d["WER (bucket)"] = pd.cut(d.wer, [-0.01, 0, 0.1, 0.25, 0.5, 100],
                                       labels=["0 (sin error)", "0–10 %", "10–25 %", "25–50 %", ">50 %"])
            g = d.groupby("WER (bucket)", observed=True).agg(n=("id", "size"), acc_A=("ok_int_A", "mean"), acc_B=("ok_int_B", "mean")).reset_index()
            st.plotly_chart(bars(g, "WER (bucket)", ["acc_A", "acc_B"], height=360, title="Accuracy de intención según WER de la frase",
                                 yaxis_range=[0, 1]), width="stretch")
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
                if f.any() and (~f).any():
                    st.write(f"**{s}:** marcadas {f.mean():.1%} · error de intención marcadas {1 - d.loc[f, f'ok_int_{s}'].mean():.1%} "
                             f"vs aceptadas {1 - d.loc[~f, f'ok_int_{s}'].mean():.1%}")

        st.subheader("Intenciones que más pierden")
        pi = d.groupby("intencion_real").agg(n=("id", "size"), acc_A=("ok_int_A", "mean"), acc_B=("ok_int_B", "mean")).reset_index()
        pi["pérdida (pts)"] = ((pi.acc_A - pi.acc_B) * 100).round(1)
        minn = st.slider("Mínimo de frases por intención", 1, 30, 8)
        st.dataframe(pi[pi.n >= minn].sort_values("pérdida (pts)", ascending=False).head(15), hide_index=True, width="stretch")

        st.subheader("Casos")
        modo = st.selectbox("Filtro", ["Intención: A acierta, B falla (efecto Whisper)", "Intención: A falla, B acierta",
                                       "Entidades distintas entre A y B", "Entidad detectada con otro valor (B)",
                                       "Solo con errores de WER", "Todas"])
        v = d
        if modo.startswith("Intención: A acierta"): v = v[v.ok_int_A & ~v.ok_int_B]
        elif modo.startswith("Intención: A falla"): v = v[~v.ok_int_A & v.ok_int_B]
        elif modo.startswith("Entidades distintas"): v = v[v.entidades_pred_A.apply(sorted) != v.entidades_pred_B.apply(sorted)]
        elif modo.startswith("Entidad detectada"): v = v[(v.falt_par_B > v.falt_tipo_B)]
        elif modo.startswith("Solo"): v = v[v.wer > 0]
        st.write(f"{len(v)} casos")
        show = v[["texto_referencia", "texto_whisper", "wer", "intencion_real", "intencion_pred_A", "intencion_pred_B",
                  "entidades_reales", "entidades_pred_A", "entidades_pred_B", "confianza_A", "confianza_B",
                  "sexo", "edad", "slot_method"]].copy()
        for c in ("entidades_reales", "entidades_pred_A", "entidades_pred_B"):
            show[c] = show[c].astype(str)
        st.dataframe(show.sort_values("wer", ascending=False), hide_index=True, width="stretch")

# ---- Grupos -----------------------------------------------------------------
with T["grupos"]:
    st.subheader("WER y pérdida por grupo de hablantes")
    dim_lbl = st.radio("Agrupar por", ["Sexo", "Edad (grupos)", "slot_method"], horizontal=True)
    dim = {"Sexo": "sexo", "Edad (grupos)": "grupo_edad", "slot_method": "slot_method"}[dim_lbl]
    order = (AGE_LAB + ["Sin dato"]) if dim == "grupo_edad" else None
    rows = []
    for m_, dm in F.items():
        if dm.empty: continue
        g = dm.groupby(dim).agg(frases=("id", "size"), wer=("wer", "mean"), sin_error=("wer", lambda x: (x == 0).mean()),
                                acc_A=("ok_int_A", "mean"), acc_B=("ok_int_B", "mean"),
                                nref=("n_ref", "sum"), fpB=("falt_par_B", "sum")).reset_index()
        g["Modelo"] = m_
        rows.append(g)
    if not rows:
        st.warning("Los filtros no dejan ninguna frase.")
    else:
        G = pd.concat(rows)
        G["WER medio (%)"] = (100 * G.wer).round(1)
        G["Pérdida intención (pts)"] = ((G.acc_A - G.acc_B) * 100).round(1)
        G["Faltante por par B (%)"] = (100 * G.fpB / G.nref.where(G.nref > 0)).round(1)
        if order: G[dim] = pd.Categorical(G[dim], [o for o in order if o in set(G[dim])], ordered=True)
        G = G.sort_values(dim)
        l, r = st.columns(2)
        wg_ = G[G.Modelo == G.Modelo.iloc[0]]
        fig = px.bar(wg_, x=dim, y="WER medio (%)", text="WER medio (%)", color_discrete_sequence=[CB], title="WER medio")
        fig.update_layout(height=340, margin=dict(t=50), xaxis_title=None)
        l.plotly_chart(fig, width="stretch")
        fig = px.bar(G, x=dim, y="Pérdida intención (pts)", color="Modelo", barmode="group", text="Pérdida intención (pts)",
                     color_discrete_map=MCOL, title="Pérdida de accuracy de intención A − B")
        fig.update_layout(height=340, margin=dict(t=50), xaxis_title=None, legend=dict(orientation="h", y=1.15))
        r.plotly_chart(fig, width="stretch")
        st.dataframe(G[[dim, "Modelo", "frases", "WER medio (%)", "Pérdida intención (pts)", "Faltante por par B (%)"]],
                     hide_index=True, width="stretch")
        if (G.frases < 100).any():
            st.warning("Hay grupos con menos de 100 frases: las diferencias no son concluyentes.")

        st.subheader("¿Es estable entre splits? (WER medio, sin filtros)")
        base_all = RAW["BERT"].groupby(["split", dim]).wer.mean().mul(100).round(1).reset_index(name="WER medio (%)")
        if order:
            base_all[dim] = pd.Categorical(base_all[dim], order, ordered=True)
            base_all = base_all.sort_values(dim)
        fig = px.bar(base_all, x=dim, y="WER medio (%)", color="split", barmode="group", text="WER medio (%)",
                     color_discrete_map={"test": "#264653", "validation": "#adb5bd"})
        fig.update_layout(height=340, margin=dict(t=10), xaxis_title=None, legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.caption("Si el orden de los grupos cambia entre validation y test, la diferencia no es un efecto estable. "
                   "Edad «Sin dato» = hablantes sin metadatos (322 frases). Sin id de hablante no se pueden dar intervalos de confianza.")

# ---- Cautelas ---------------------------------------------------------------
with T["caut"]:
    st.subheader("Cautelas")
    st.markdown(
        "- **Una sola semilla** y **un solo tamaño de Whisper** (small). El error estándar de la accuracy en test es ~0.7 pts: diferencias de 1–2 pts "
        "entre modelos requieren intervalo de confianza o prueba pareada (McNemar / bootstrap). Las pérdidas A − B (4–13 pts) son bastante mayores.\n"
        "- **Habla leída y limpia:** en habla espontánea o con ruido las pérdidas serían mayores; el WER es optimista.\n"
        "- **Metadatos:** 26 frases de test (y 9 de validation) con `is_validated = False`, no filtradas.\n"
        "- **Grupos de hablantes:** sin id de hablante las frases de un mismo hablante no son independientes; los grupos son chicos y sus diferencias "
        "no se sostienen entre splits. No se concluye sobre personas.\n"
        "- **`acento` no se usa:** `first_language` tiene un solo valor («Spanish»), así que no permite comparar grupos. "
        "«Sin dato» (322 frases) son hablantes sin metadatos.\n"
        "- **Edad:** los rangos 18–24, 25–29, 30–34 y 35+ son una elección del dashboard, no del dataset.\n"
        "- **WER > 1:** unas pocas frases con más inserciones que palabras de referencia (posibles alucinaciones) inflan el WER medio.\n"
        "- **Mecanismo de pérdida de BERT** (valores equivocados): hipótesis respaldada por el F1 solo de tipo; confirmar con el filtro "
        "«Entidad detectada con otro valor» en Explorar casos.\n"
        "- **Pestañas «Resumen», «BERT vs baseline», «Entidades», «Baja confianza» y «Validation vs test»** muestran los números del informe de test "
        "(`conclusiones_test.md`), fijos; **KPIs, Explorar casos y Grupos** se calculan desde los CSV y responden a los filtros."
    )
