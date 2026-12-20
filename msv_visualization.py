"""Plotly-Figuren der Demo (alle Achsen fest: `fixedrange`, damit Touch-Scrollen nicht am Bild hängen bleibt)."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import msv_constants as C
import msv_evaluation as Ev

CONFIG = {"displayModeBar": False}


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def build_kurven(ergebnis, boden, fenster=C.FENSTER_FUER_KURVEN):
    """Vier kleine Kurven nebeneinander: Fehler (RMS gegen V*, gleiches Gewicht je Fach) gegen n, ein Bild je Fenster.
    Grün gefüllte größere Punkte: das Band (alle n, deren Fehler höchstens einen Standardfehler über dem besten liegt); Stern: das beste n; grau gestrichelt: der Boden."""
    titel = [C.FENSTER_NAMEN[f].replace(" (", "<br>(") for f in fenster]
    fig = make_subplots(rows=1, cols=len(fenster), subplot_titles=titel, horizontal_spacing=0.07)
    for c, f in enumerate(fenster, start=1):
        t = ergebnis[f]
        namen = [Ev.n_name(z["n"]) for z in t["zeilen"]]
        fig.add_trace(go.Scatter(x=namen, y=[z["mittel"] for z in t["zeilen"]], mode="lines+markers", line=dict(color=C.FARBE_FEHLER, width=2),
                                 marker=dict(size=[10 if z["n"] in t["band"] else 6 for z in t["zeilen"]], color=[C.FARBE_BANDPUNKT if z["n"] in t["band"] else C.FARBE_FEHLER for z in t["zeilen"]]),
                                 error_y=dict(type="data", array=[z["se"] for z in t["zeilen"]], visible=True, thickness=1, width=2),
                                 hovertemplate="n = %{x}<br>Fehler %{y:.4f}<extra></extra>", showlegend=False), row=1, col=c)
        b = t["zeilen"][t["best"]]
        fig.add_trace(go.Scatter(x=[Ev.n_name(b["n"])], y=[b["mittel"]], mode="markers", marker=dict(symbol="star", size=14, color=C.FARBE_BESTES, line=dict(color="white", width=1)),
                                 hovertemplate="bestes n = %{x}<extra></extra>", showlegend=False), row=1, col=c)
        if boden and boden > C.BODEN_MIN:
            fig.add_hline(y=boden, line=dict(color=C.FARBE_BODEN, dash="dash", width=1), row=1, col=c)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=[Ev.n_name(n) for n in C.NS], title_text="n")
    fig.update_yaxes(rangemode="tozero")
    fig.update_yaxes(title_text="Fehler", row=1, col=1)
    fig.update_annotations(font_size=11)
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=60, b=10), showlegend=False)
    return _fest(fig)


def build_gang(zeilen, weg, p):
    """Balken je λ: Schritte bis zur guten Politik, gestapelt in „erster Treffer“ (grau) und „danach“ (rot); Mittel über die Läufe."""
    lam = [f"λ = {z['lam']:g}".replace(".", ",") for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=lam, x=[z["erster"] for z in zeilen], orientation="h", name="bis zum ersten Treffer (Suche)", marker_color=C.FARBE_ERSTER,
                         hovertemplate="%{y}: erster Treffer nach %{x:.0f} Schritten<extra></extra>"))
    fig.add_trace(go.Bar(y=lam, x=[z["danach_mittel"] for z in zeilen], orientation="h", name="danach (Weitergeben)", marker_color=C.FARBE_DANACH,
                         hovertemplate="%{y}: danach %{x:.0f} Schritte<extra></extra>"))
    for z, name in zip(zeilen, lam):
        fig.add_annotation(x=z["schritte"], y=name, text=f" {z['schritte']:.0f}", showarrow=False, xanchor="left", font=dict(size=11))
    fig.update_layout(barmode="stack", height=310, margin=dict(l=10, r=60, t=10, b=10), legend=dict(orientation="h", y=-0.2),
                      xaxis_title="Schritte bis zur guten Politik (Mittel über die Läufe)")
    fig.update_yaxes(autorange="reversed")
    return _fest(fig)
