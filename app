import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime
import base64, io, warnings
warnings.filterwarnings("ignore")

from engine import load, enrich, snapshot, classify, recommend, portfolio_summary, THR, _fmt

# ─────────────────────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────────────────────
C = {
    "bg":      "#080B0F", "surface": "#0D1117", "s2": "#141920",
    "s3":      "#1C2333", "border":  "#21262D", "b2": "#30363D",
    "text":    "#E6EDF3", "t2":      "#8B949E", "t3": "#484F58",
    "accent":  "#58A6FF", "green":   "#3FB950", "red":    "#F85149",
    "orange":  "#D29922", "purple":  "#8957E5", "cyan":   "#39D0D8",
    "gold":    "#E3B341", "mono":    "Courier New, monospace",
    "sans":    "Segoe UI, system-ui, sans-serif",
}
STATUS_COLOR = {"CRITICAL": C["red"], "MATERIAL": "#FF6B6B",
                "WATCH": C["orange"], "POSITIVE": C["green"], "FLAT": C["t2"]}
INSTR_COLOR  = {"FX SPOT": C["accent"], "FX SWAP": C["purple"],
                "OUTRIGHT": C["orange"], "NDF": C["cyan"]}

def pcfg():
    return dict(
        paper_bgcolor=C["surface"], plot_bgcolor=C["surface"],
        font=dict(family=C["mono"], color=C["t2"], size=11),
        margin=dict(l=55, r=20, t=38, b=38),
        xaxis=dict(gridcolor=C["border"], zerolinecolor=C["b2"]),
        yaxis=dict(gridcolor=C["border"], zerolinecolor=C["b2"]),
        hoverlabel=dict(bgcolor=C["s3"], font_size=11, font_family=C["mono"]),
    )

# ─────────────────────────────────────────────────────────────
# PRIMITIVES
# ─────────────────────────────────────────────────────────────
def pill(text, color):
    return html.Span(text, style={
        "background": color+"28", "color": color,
        "border": f"1px solid {color}55", "borderRadius": "3px",
        "padding": "2px 8px", "fontSize": "10px", "fontFamily": C["mono"],
        "fontWeight": "700", "letterSpacing": "0.08em", "whiteSpace": "nowrap",
    })

def card(children, accent=None, style=None):
    base = {"background": C["surface"], "borderRadius": "5px",
            "border": f"1px solid {C['border']}",
            "borderTop": f"2px solid {accent or C['accent']}", "overflow": "hidden"}
    if style:
        base.update(style)
    return html.Div(children, style=base)

def sec_hdr(title, right=None, color=None):
    return html.Div([
        html.Span(title, style={"fontFamily": C["mono"], "fontSize": "10px",
                                "fontWeight": "700", "letterSpacing": "0.15em",
                                "textTransform": "uppercase", "color": color or C["t2"]}),
        right or html.Div(),
    ], style={"display": "flex", "justifyContent": "space-between", "alignItems": "center",
              "padding": "10px 14px", "borderBottom": f"1px solid {C['border']}",
              "background": C["s2"]})

def kpi(label, value, sub, bc, vc=None):
    return html.Div([
        html.Div(style={"height": "2px", "background": bc}),
        html.Div([
            html.Div(label, style={"fontFamily": C["mono"], "fontSize": "9px",
                                   "letterSpacing": "0.14em", "textTransform": "uppercase",
                                   "color": C["t3"], "marginBottom": "5px"}),
            html.Div(value, style={"fontFamily": C["mono"], "fontSize": "22px",
                                   "fontWeight": "700", "color": vc or bc, "lineHeight": "1.1"}),
            html.Div(sub, style={"fontFamily": C["mono"], "fontSize": "9px",
                                 "color": C["t3"], "marginTop": "3px"}),
        ], style={"padding": "10px 13px"}),
    ], style={"background": C["surface"], "border": f"1px solid {C['border']}",
              "borderRadius": "4px", "flex": "1", "minWidth": "130px"})

def urg_bar(score):
    col = C["red"] if score >= 70 else C["orange"] if score >= 40 else C["gold"]
    return html.Div([
        html.Div(style={"height": "4px", "borderRadius": "2px",
                        "background": f"linear-gradient(90deg,{col} {score}%,{C['b2']} {score}%)"}),
        html.Div(f"Urgency {score}/100", style={"fontFamily": C["mono"], "fontSize": "9px",
                                                "color": col, "marginTop": "2px"}),
    ])

TH = {"fontFamily": C["mono"], "fontSize": "9px", "color": C["t3"],
      "letterSpacing": "0.12em", "textTransform": "uppercase",
      "padding": "7px 12px", "borderBottom": f"1px solid {C['border']}", "whiteSpace": "nowrap"}
TD = {"fontFamily": C["mono"], "fontSize": "12px", "padding": "8px 12px",
      "borderBottom": f"1px solid {C['border']}"}

# ─────────────────────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────────────────────
def fig_bar(snap):
    s = snap.sort_values("USDBalance")
    colors = [classify(v)[1] for v in s["USDBalance"]]
    fig = go.Figure(go.Bar(
        x=s["currency"], y=s["USDBalance"],
        marker=dict(color=colors, opacity=0.85, line_width=0),
        text=[_fmt(v) for v in s["USDBalance"]],
        textposition="outside",
        textfont=dict(size=9, color=C["t2"], family=C["mono"]),
        hovertemplate="<b>%{x}</b><br>%{y:$,.0f}<extra></extra>",
    ))
    for tv, tc, tl in [(THR["material"], C["red"], "Material"),
                       (THR["critical"], "#7f0000", "Critical")]:
        fig.add_hline(y=tv, line=dict(color=tc, width=1, dash="dash"),
                      annotation_text=tl,
                      annotation_font=dict(color=tc, size=9, family=C["mono"]),
                      annotation_position="top right")
    fig.add_hline(y=0, line=dict(color=C["t3"], width=0.7))
    fig.update_layout(**pcfg(), height=280, showlegend=False,
                      title=dict(text="ALL ACCOUNTS — USD EQUIVALENT",
                                 font=dict(size=10, color=C["t2"])))
    return fig

def fig_tl(df, ccy):
    sub = df[df["currency"] == ccy]
    fig = make_subplots(rows=2, cols=1, row_heights=[0.72, 0.28],
                        shared_xaxes=True, vertical_spacing=0.04)
    for acc, grp in sub.groupby("accountNumber"):
        grp = grp.sort_values("date")
        fig.add_trace(go.Scatter(
            x=grp["date"], y=grp["USDBalance"],
            name=f"Acc {acc}", mode="lines",
            line=dict(color=C["accent"], width=2),
            fill="tozeroy", fillcolor=C["accent"]+"18",
            hovertemplate="<b>%{x|%d %b %Y}</b><br>%{y:$,.0f}<extra></extra>",
        ), row=1, col=1)
        if "ma5" in grp.columns:
            fig.add_trace(go.Scatter(
                x=grp["date"], y=grp["ma5"], name="MA5", mode="lines",
                line=dict(color=C["t3"], width=1, dash="dot"), hoverinfo="skip",
            ), row=1, col=1)
        grp = grp.copy()
        grp["delta"] = grp["USDBalance"].diff()
        fig.add_trace(go.Bar(
            x=grp["date"], y=grp["delta"], name="Δ1D",
            marker=dict(color=[C["green"] if d >= 0 else C["red"]
                               for d in grp["delta"].fillna(0)], opacity=0.7),
            hovertemplate="%{x|%d %b}: %{y:$+,.0f}<extra></extra>",
        ), row=2, col=1)
    for tv, tc in [(THR["material"], C["red"]), (THR["critical"], "#7f0000")]:
        fig.add_hline(y=tv, row=1, col=1, line=dict(color=tc, width=1, dash="dash"))
    fig.add_hline(y=0, row=1, col=1, line=dict(color=C["t3"], width=0.6))
    fig.update_layout(**pcfg(), height=360,
                      title=dict(text=f"{ccy} — BALANCE HISTORY",
                                 font=dict(size=10, color=C["t2"])),
                      legend=dict(orientation="h", y=1.06, font=dict(size=9)),
                      hovermode="x unified")
    fig.update_yaxes(gridcolor=C["border"])
    return fig

def fig_heat(df):
    pivot = (df.pivot_table(index="date", columns="currency", values="zscore")
               .dropna(how="all").iloc[-15:])
    if pivot.empty:
        return go.Figure(layout={**pcfg(), "height": 300})
    fig = go.Figure(go.Heatmap(
        z=pivot.values.T, x=pivot.index.strftime("%d %b"), y=pivot.columns.tolist(),
        colorscale=[[0,"#7f0000"],[0.35,C["s3"]],[0.5,C["s2"]],[0.65,C["s3"]],[1,"#1a4731"]],
        zmid=0,
        text=np.round(pivot.values.T, 1), texttemplate="%{text}σ",
        textfont=dict(size=8, family=C["mono"]),
        hovertemplate="<b>%{y}</b> | %{x}<br>Z: %{z:.2f}σ<extra></extra>",
        colorbar=dict(thickness=10, tickfont=dict(color=C["t2"], size=9),
                      title=dict(text="σ", font=dict(color=C["t2"]))),
    ))
    fig.update_layout(**pcfg(), height=300,
                      title=dict(text="Z-SCORE HEATMAP — 15 TRADING DAYS",
                                 font=dict(size=10, color=C["t2"])),
                      margin=dict(l=60, r=60, t=38, b=38),
                      xaxis=dict(tickangle=-30, tickfont=dict(size=9)),
                      yaxis=dict(tickfont=dict(size=9, family=C["mono"])))
    return fig

def fig_scatter(snap):
    fig = go.Figure()
    for st, grp in snap.groupby(snap["USDBalance"].apply(lambda v: classify(v)[0])):
        col = STATUS_COLOR.get(st, C["t2"])
        fig.add_trace(go.Scatter(
            x=grp["USDBalance"],
            y=grp.get("trend_slope", pd.Series(np.zeros(len(grp)), index=grp.index)),
            mode="markers+text", text=grp["currency"],
            textfont=dict(size=9, color=C["t2"], family=C["mono"]),
            textposition="top center",
            marker=dict(size=12, color=col, opacity=0.8, line=dict(width=1, color=C["bg"])),
            name=st,
            hovertemplate="<b>%{text}</b><br>USD:%{x:$,.0f}<br>Slope:%{y:$+,.0f}/d<extra></extra>",
        ))
    fig.add_vline(x=THR["material"], line=dict(color=C["red"], dash="dash", width=1))
    fig.add_vline(x=THR["critical"], line=dict(color="#7f0000", dash="dot", width=1))
    fig.add_hline(y=0, line=dict(color=C["t3"], width=0.7))
    fig.update_layout(**pcfg(), height=260,
                      title=dict(text="BALANCE vs TREND SLOPE", font=dict(size=10, color=C["t2"])),
                      xaxis_title="USD Balance", yaxis_title="$/day",
                      legend=dict(orientation="h", y=-0.32, font=dict(size=9)))
    return fig

# ─────────────────────────────────────────────────────────────
# REC CARD
# ─────────────────────────────────────────────────────────────
def rec_card(row):
    sc  = STATUS_COLOR.get(row["status"], C["t2"])
    ic  = INSTR_COLOR.get(row["instrument"], C["accent"])
    cc  = C["green"] if row["cost_usd"] < 1000 else C["orange"] if row["cost_usd"] < 10000 else C["red"]
    d1c = C["green"] if row["delta_1d_usd"] >= 0 else C["red"]
    zc  = C["red"] if row["zscore"] < -2 else C["orange"] if row["zscore"] < -1 else C["t2"]
    return html.Div([
        html.Div(style={"position":"absolute","left":0,"top":0,"bottom":0,"width":"3px","background":sc}),
        html.Div([
            html.Div([
                html.Span(row["currency"], style={"fontFamily":C["mono"],"fontSize":"22px",
                                                  "fontWeight":"700","color":sc}),
                html.Div(str(row.get("account",""))[:38],
                         style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"],"marginTop":"1px"}),
            ]),
            html.Div([pill(row["instrument"], ic), html.Span(" "), pill(row["status"], sc)],
                     style={"display":"flex","gap":"4px","flexWrap":"wrap","justifyContent":"flex-end"}),
        ], style={"display":"flex","justifyContent":"space-between","marginBottom":"10px"}),
        html.Div([
            html.Div([html.Div("BALANCE",style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"],"letterSpacing":"0.1em"}),
                      html.Div(_fmt(row["usd_balance"]),style={"fontFamily":C["mono"],"fontSize":"13px","color":C["red"],"fontWeight":"700"})]),
            html.Div([html.Div("Δ 1D",style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"],"letterSpacing":"0.1em"}),
                      html.Div(_fmt(row["delta_1d_usd"]),style={"fontFamily":C["mono"],"fontSize":"13px","color":d1c,"fontWeight":"600"})]),
            html.Div([html.Div("TENOR",style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"],"letterSpacing":"0.1em"}),
                      html.Div(row["tenor"],style={"fontFamily":C["mono"],"fontSize":"13px","color":C["text"]})]),
            html.Div([html.Div("NOTIONAL",style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"],"letterSpacing":"0.1em"}),
                      html.Div(_fmt(row["notional_usd"]),style={"fontFamily":C["mono"],"fontSize":"13px","color":C["orange"]})]),
            html.Div([html.Div("EST. COST",style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"],"letterSpacing":"0.1em"}),
                      html.Div(f"${row['cost_usd']:,.0f}",style={"fontFamily":C["mono"],"fontSize":"13px","color":cc})]),
            html.Div([html.Div("Z-SCORE",style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"],"letterSpacing":"0.1em"}),
                      html.Div(f"{row['zscore']:+.1f}σ",style={"fontFamily":C["mono"],"fontSize":"13px","color":zc})]),
        ], style={"display":"grid","gridTemplateColumns":"repeat(3,1fr)","gap":"8px","marginBottom":"10px"}),
        urg_bar(row["urgency_score"]),
        html.Div(row["rationale"], style={"fontFamily":C["mono"],"fontSize":"10px","color":C["t2"],
                                          "lineHeight":"1.6","borderTop":f"1px solid {C['border']}",
                                          "paddingTop":"8px","marginTop":"8px"}),
        html.Div("⚠ NDF — Capital controls apply. Execute via NDF desk.",
                 style={"fontFamily":C["mono"],"fontSize":"9px","color":C["cyan"],"marginTop":"6px"}
                 ) if row.get("is_ndf") else html.Div(),
    ], style={"position":"relative","background":C["s2"],"border":f"1px solid {C['b2']}",
              "borderRadius":"4px","padding":"13px 13px 13px 17px","overflow":"hidden"})

# ─────────────────────────────────────────────────────────────
# BALANCE TABLE
# ─────────────────────────────────────────────────────────────
def bal_table(snap):
    s = snap.sort_values("USDBalance")
    rows = []
    for _, r in s.iterrows():
        st, col = classify(r["USDBalance"])
        d1c = C["green"] if r.get("delta_1d_usd", 0) >= 0 else C["red"]
        slc = C["red"] if r.get("trend_slope", 0) < -5000 else (C["green"] if r.get("trend_slope", 0) > 3000 else C["t2"])
        rows.append(html.Tr([
            html.Td([html.Span("● ", style={"color":col,"fontSize":"8px"}),
                     html.Span(r["currency"], style={"fontWeight":"700","color":col,"fontSize":"13px"})],
                    style={**TD,"textAlign":"left"}),
            html.Td(str(r.get("accountNumber","—")), style={**TD,"color":C["t3"],"textAlign":"left"}),
            html.Td(_fmt(r["USDBalance"]), style={**TD,"color":col,"fontWeight":"700","textAlign":"right"}),
            html.Td(_fmt(r.get("delta_1d_usd",0)), style={**TD,"color":d1c,"textAlign":"right"}),
            html.Td(f"{r.get('trend_slope',0)/1e3:+.1f}K/d", style={**TD,"color":slc,"textAlign":"right"}),
            html.Td(f"{r.get('zscore',0):+.1f}σ", style={**TD,"color":C["t2"],"textAlign":"right"}),
            html.Td(pill(st, col), style={**TD,"textAlign":"center"}),
        ], style={"background": col+"08" if st in ("CRITICAL","MATERIAL") else "transparent"}))
    thead = html.Thead(html.Tr([
        html.Th(h, style={**TH,"textAlign":"left" if i<2 else "right" if i<6 else "center"})
        for i, h in enumerate(["CCY","Account","USD Balance","Δ 1D","Slope","Z-Score","Status"])
    ], style={"background":C["s2"]}))
    return html.Div(
        html.Table([thead, html.Tbody(rows)], style={"width":"100%","borderCollapse":"collapse"}),
        style={"overflowY":"auto","maxHeight":"360px"})

# ─────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────
app = dash.Dash(__name__, suppress_callback_exceptions=True,
                external_stylesheets=[], title="Treasury FX Dashboard")

app.layout = html.Div([
    dcc.Store(id="store-df"), dcc.Store(id="store-snap"),
    dcc.Interval(id="clock", interval=1000, n_intervals=0),

    html.Div([
        html.Div([
            html.Span("◈ ", style={"color":C["accent"],"fontSize":"18px"}),
            html.Span("TREASURY", style={"fontFamily":C["mono"],"fontSize":"15px",
                                         "fontWeight":"700","color":C["accent"],"letterSpacing":"0.12em"}),
            html.Span(" / FX BALANCE DASHBOARD  v2.0",
                      style={"fontFamily":C["mono"],"fontSize":"12px","color":C["t2"],"letterSpacing":"0.08em"}),
        ]),
        html.Span(id="clock-val", style={"fontFamily":C["mono"],"fontSize":"12px","color":C["t2"]}),
    ], style={"background":C["surface"],"borderBottom":f"1px solid {C['border']}",
              "padding":"0 24px","height":"50px",
              "display":"flex","alignItems":"center","justifyContent":"space-between",
              "position":"sticky","top":0,"zIndex":999}),

    html.Div([
        dcc.Upload(id="upload",
            children=html.Div([
                html.Span("⬆  ", style={"color":C["accent"],"fontSize":"16px"}),
                html.Span("DROP YOUR TMS BALANCE FILE HERE",
                          style={"fontFamily":C["mono"],"fontWeight":"700","color":C["text"],
                                 "fontSize":"12px","letterSpacing":"0.1em"}),
                html.Span("  (.xlsx | .csv)",
                          style={"color":C["t3"],"fontSize":"11px","fontFamily":C["mono"]}),
                html.Div("Expected columns: date | FinancialAccountBalance | USDBalance | currency | accountName | accountNumber",
                         style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"],"marginTop":"4px"}),
            ]),
            accept=".xlsx,.xls,.csv",
            style={"border":f"2px dashed {C['accent']}55","borderRadius":"5px",
                   "padding":"18px 24px","textAlign":"center",
                   "background":C["surface"],"cursor":"pointer"},
        ),
        html.Div(id="upload-msg", style={"marginTop":"6px","fontFamily":C["mono"],"fontSize":"11px"}),
        html.Div(id="dashboard"),
    ], style={"padding":"20px 24px","maxWidth":"1900px","margin":"0 auto"}),

], style={"background":C["bg"],"color":C["text"],"minHeight":"100vh",
          "fontFamily":C["sans"],"fontSize":"13px"})

# ── Callbacks ─────────────────────────────────────────────────

@app.callback(Output("clock-val","children"), Input("clock","n_intervals"))
def tick(_):
    return datetime.utcnow().strftime("● %d %b %Y  %H:%M:%S UTC")

@app.callback(
    Output("store-df","data"), Output("store-snap","data"), Output("upload-msg","children"),
    Input("upload","contents"), State("upload","filename"),
)
def process_upload(contents, filename):
    if not contents:
        return None, None, ""
    try:
        _, b64 = contents.split(",")
        raw = base64.b64decode(b64)
        path = f"/tmp/{filename}"
        with open(path,"wb") as f:
            f.write(raw)
        df   = load(path)
        df   = enrich(df)
        snap = snapshot(df)
        msg  = html.Span([
            html.Span("✓  ", style={"color":C["green"]}),
            html.Span(f"{filename}  —  ", style={"color":C["t2"]}),
            html.Span(f"{len(df):,} rows | {df['currency'].nunique()} currencies "
                      f"| {df['date'].nunique()} dates "
                      f"| latest: {df['date'].max().strftime('%d %b %Y')}",
                      style={"color":C["text"],"fontWeight":"700"}),
        ])
        return df.to_json(date_format="iso",orient="split"), snap.to_json(date_format="iso",orient="split"), msg
    except Exception as e:
        return None, None, html.Span(f"⚠ Error: {e}", style={"color":C["red"]})

@app.callback(
    Output("dashboard","children"),
    Input("store-snap","data"), State("store-df","data"),
    prevent_initial_call=True,
)
def render(snap_json, df_json):
    if not snap_json or not df_json:
        return html.Div()
    df   = pd.read_json(io.StringIO(df_json),  orient="split")
    snap = pd.read_json(io.StringIO(snap_json), orient="split")
    df["date"]   = pd.to_datetime(df["date"])
    snap["date"] = pd.to_datetime(snap["date"])
    recs = recommend(snap)
    kpis = portfolio_summary(snap)
    max_d = kpis["max_date"].strftime("%d %b %Y") if pd.notna(kpis["max_date"]) else "—"

    # KPIs
    kpi_row = html.Div([
        kpi("Net Position", _fmt(kpis["total_usd"]), f"As of {max_d}",
            C["green"] if kpis["total_usd"]>=0 else C["red"],
            C["green"] if kpis["total_usd"]>=0 else C["red"]),
        kpi("Critical",           str(kpis["n_critical"]),  f"< {_fmt(THR['critical'])}", C["red"]),
        kpi("Material Negative",  str(kpis["n_material"]),  f"< {_fmt(THR['material'])}", "#FF6B6B"),
        kpi("Watch List",         str(kpis["n_watch"]),     f"< {_fmt(THR['watch'])}", C["orange"]),
        kpi("Total Neg Exposure", _fmt(kpis["total_negative_usd"]), "Aggregated USD", C["red"]),
        kpi("Currencies",         str(kpis["n_currencies"]), "Monitored", C["accent"], C["t2"]),
    ], style={"display":"flex","gap":"10px","marginBottom":"16px","flexWrap":"wrap"})

    # Alert table
    neg = snap[snap["USDBalance"]<0].sort_values("USDBalance")
    alert_rows = []
    for _, r in neg.iterrows():
        st, col = classify(r["USDBalance"])
        sl = r.get("trend_slope",0) or 0
        tc = C["red"] if sl<-3000 else (C["green"] if sl>3000 else C["t2"])
        ts = "↘ worsening" if sl<-3000 else ("↗ improving" if sl>3000 else "→ stable")
        alert_rows.append(html.Tr([
            html.Td(html.B(r["currency"],style={"color":col,"fontSize":"14px","fontFamily":C["mono"]}),
                    style={"padding":"9px 12px"}),
            html.Td(str(r.get("accountNumber","—")),
                    style={"fontFamily":C["mono"],"fontSize":"11px","color":C["t3"],"padding":"9px 12px"}),
            html.Td(_fmt(r["USDBalance"]),
                    style={"fontFamily":C["mono"],"color":col,"fontWeight":"700",
                           "textAlign":"right","padding":"9px 12px"}),
            html.Td(_fmt(r.get("delta_1d_usd",0)),
                    style={"fontFamily":C["mono"],"textAlign":"right","padding":"9px 12px",
                           "color":C["green"] if r.get("delta_1d_usd",0)>=0 else C["red"]}),
            html.Td(html.Span(ts,style={"color":tc,"fontFamily":C["mono"],"fontSize":"11px"}),
                    style={"padding":"9px 12px"}),
            html.Td(f"{r.get('zscore',0):+.1f}σ",
                    style={"fontFamily":C["mono"],"textAlign":"right","padding":"9px 12px",
                           "color":C["red"] if abs(r.get("zscore",0))>2 else C["t2"]}),
            html.Td(pill(st,col), style={"padding":"9px 12px","textAlign":"center"}),
        ], style={"borderBottom":f"1px solid {C['border']}","background":col+"09"}))

    alert_panel = card([
        sec_hdr(f"⚠  NEGATIVE BALANCES — {len(neg)} positions",
                html.Span(f"Latest: {max_d}",style={"fontFamily":C["mono"],"fontSize":"9px","color":C["t3"]}),
                color=C["red"]),
        html.Div(html.Table([
            html.Thead(html.Tr([
                html.Th(h, style={**TH,"textAlign":"center" if h=="STATUS" else
                                  "right" if h in ("USD Equiv","Δ 1D","Z-Score") else "left"})
                for h in ["CCY","Account","USD Equiv","Δ 1D","Trend","Z-Score","Status"]
            ], style={"background":C["s2"]})),
            html.Tbody(alert_rows if alert_rows else [
                html.Tr(html.Td("✓  No negative balances",colSpan=7,
                               style={"textAlign":"center","padding":"20px",
                                      "color":C["green"],"fontFamily":C["mono"]}))
            ]),
        ], style={"width":"100%","borderCollapse":"collapse"}), style={"overflowX":"auto"}),
    ], accent=C["red"], style={"marginBottom":"16px"})

    # Recommendations
    rec_panel = card([
        sec_hdr(f"◆  HEDGING RECOMMENDATIONS — {len(recs)} actions",
                html.Div([pill("FX SPOT",C["accent"]),html.Span(" "),pill("FX SWAP",C["purple"]),
                          html.Span(" "),pill("OUTRIGHT",C["orange"]),html.Span(" "),pill("NDF",C["cyan"])],
                         style={"display":"flex","gap":"4px"}), color=C["orange"]),
        html.Div(
            [rec_card(r) for _, r in recs.iterrows()] if not recs.empty else [
                html.Div("✓ No hedging action required",
                         style={"padding":"24px","color":C["green"],"fontFamily":C["mono"],"fontSize":"12px"})
            ],
            style={"display":"grid","gridTemplateColumns":"repeat(auto-fill,minmax(350px,1fr))",
                   "gap":"12px","padding":"14px"},
        ),
    ], accent=C["orange"], style={"marginBottom":"16px"})

    # Timeline
    all_ccys = sorted(df["currency"].unique())
    neg_ccys = sorted(snap[snap["USDBalance"]<0]["currency"].unique())
    default  = neg_ccys[0] if neg_ccys else (all_ccys[0] if all_ccys else "GBP")

    tl_panel = card([
        sec_hdr("◈  BALANCE HISTORY",
                dcc.Dropdown(id="ccy-select",
                    options=[{"label":c,"value":c} for c in all_ccys],
                    value=default, clearable=False,
                    style={"width":"90px","fontSize":"11px","fontFamily":C["mono"],"background":C["s3"]}),
                color=C["purple"]),
        dcc.Graph(id="fig-tl", figure=fig_tl(df,default),
                  config={"displayModeBar":True,"modeBarButtonsToRemove":["lasso2d","select2d"]},
                  style={"padding":"8px"}),
    ], accent=C["purple"])

    right = html.Div([
        card([sec_hdr("◈  Z-SCORE HEATMAP",color=C["gold"]),
              dcc.Graph(figure=fig_heat(df),config={"displayModeBar":False})],
             accent=C["gold"], style={"marginBottom":"12px"}),
        card([sec_hdr("◆  BALANCE vs TREND SLOPE",color=C["cyan"]),
              dcc.Graph(figure=fig_scatter(snap),config={"displayModeBar":False},style={"padding":"8px"})],
             accent=C["cyan"]),
    ])

    return html.Div([
        kpi_row,
        card([sec_hdr("◈  ALL ACCOUNTS — USD EQUIVALENT",color=C["accent"]),
              dcc.Graph(figure=fig_bar(snap),config={"displayModeBar":False},style={"padding":"8px"})],
             accent=C["accent"], style={"marginBottom":"16px"}),
        alert_panel,
        rec_panel,
        html.Div([
            html.Div(tl_panel, style={"flex":"1.4","minWidth":0}),
            html.Div(right,    style={"flex":"1","minWidth":0}),
        ], style={"display":"flex","gap":"14px","marginBottom":"16px"}),
        card([sec_hdr("◈  ALL POSITIONS — FULL OVERVIEW",color=C["accent"]),
              bal_table(snap)], accent=C["accent"], style={"marginBottom":"16px"}),
        html.Div("Treasury FX Dashboard v2.0",
                 style={"textAlign":"center","fontFamily":C["mono"],"fontSize":"9px",
                        "color":C["t3"],"padding":"16px 0","letterSpacing":"0.12em"}),
    ])

@app.callback(Output("fig-tl","figure"),
              Input("ccy-select","value"), State("store-df","data"),
              prevent_initial_call=True)
def upd_tl(ccy, df_json):
    if not df_json or not ccy:
        return go.Figure()
    df = pd.read_json(io.StringIO(df_json), orient="split")
    df["date"] = pd.to_datetime(df["date"])
    df = enrich(df)
    return fig_tl(df, ccy)

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  TREASURY FX DASHBOARD v2.0")
    print("  → http://localhost:8050")
    print("  Drop your TMS Excel file in the browser.")
    print("="*55+"\n")
    app.run(debug=False, host="0.0.0.0", port=8050)
