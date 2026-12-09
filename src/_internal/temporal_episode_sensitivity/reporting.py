"""Render shareable summaries from aggregate experiment tables."""

from __future__ import annotations

import html
import json
from base64 import b64encode
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

PRIORITY = ["ESSDAI válido", "ESSPRI completo", "ESSDAI + ESSPRI", "ESSDAI + labs"]
COLORS = ["#2563a5", "#1b836f", "#ad561d", "#784b90", "#747984", "#b2b7bd"]
TABLE_COLUMNS = ["scenario", "status", "patients", "visits", "patients_with_baseline",
                 "patients_with_pop", "patients_no_baseline", "lab_status"]


def figure_paths() -> dict[str, str]:
    """Map static figures to their titles."""
    return {
        "coverage": "Cobertura de actividad clínica",
        "pop": "POP y motivos de no clasificación en baseline",
        "temporal": "Coherencia temporal y valores extremos",
        "modalities": "Disponibilidad por modalidad",
        "laboratories": "Analitos válidos y co-observación con ESSDAI",
    }


def _scenarios(tables: dict[str, pd.DataFrame]) -> list[str]:
    return list(tables["scenario_summary"]["scenario"])


def draw(name: str, path: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Save one static aggregate scientific figure."""
    scenarios = _scenarios(tables)
    x = np.arange(len(scenarios))
    fig, axes = plt.subplots(1, 2 if name in {"coverage", "temporal", "laboratories"} else 1,
                             figsize=(13, 5.6), squeeze=False, layout="constrained")
    a, *other = axes.ravel()
    try:
        if name == "coverage":
            for axis, scope in zip((a, *other), ("baseline", "visit")):
                data = tables["modality_coverage"].query("scope == @scope")
                for color, measure in zip(COLORS, PRIORITY):
                    values = data.loc[data["measure"].eq(measure)].set_index("scenario").reindex(scenarios)
                    axis.plot(x[1:], values["pct"].iloc[1:], color=color, marker="o", label=measure)
                    axis.scatter(x[:1], values["pct"].iloc[:1], color=color, marker="D")
                axis.set(title=scope, ylabel="Disponibilidad (%)", ylim=(0, 103))
                axis.legend(frameon=False, fontsize=8)
        elif name == "pop":
            data = tables["population_baseline_summary"]
            selected = data[(data["scope"].eq("baseline") & ~data["category"].eq("Unclassifiable"))
                            | data["scope"].eq("baseline_reason")]
            matrix = selected.pivot(index="scenario", columns="category", values="n").reindex(scenarios)
            bottom = np.zeros(len(scenarios))
            categories = ["Pop1", "Pop2", "Pop3", "Unclassified_missing_ESSDAI",
                          "Unclassified_low_ESSDAI_missing_ESSPRI", "No baseline"]
            for color, category in zip(COLORS, categories):
                values = matrix.reindex(columns=categories)[category].fillna(0).to_numpy(dtype=float)
                a.bar(x, values, bottom=bottom, color=color, label=category)
                bottom += values
            a.set(ylabel="Pacientes (cohorte fija)")
            a.legend(frameon=False, fontsize=8, ncols=2)
        elif name == "temporal":
            time = tables["temporal_alignment"]
            for axis, scope, measure in (
                (a, "visit", "Extensión de episodio (d)"),
                (other[0], "source_row", "Distancia absoluta fuente − anclaje (d)"),
            ):
                stats = time.query("scope == @scope and measure == @measure").set_index("scenario").reindex(scenarios)
                axis.fill_between(x, stats["p25"], stats["p75"], color=COLORS[0], alpha=.23, label="IQR")
                axis.plot(x, stats["median"], marker="o", label="Mediana")
                axis.plot(x, stats["p95"], marker=".", label="P95")
                axis.scatter(x, stats["max"], marker="x", color=COLORS[2], label="Máximo")
                axis.set(title=measure, ylabel="Días", yscale="symlog")
                axis.legend(frameon=False, fontsize=8)
        elif name == "modalities":
            measures = PRIORITY + ["SF-36", "PROFAD", "MAF", "Oral/salival", "Ocular", "SGUS",
                                   "Manifestaciones", "Comorbilidades", "Medicación", "≥1 analito válido"]
            data = tables["modality_coverage"].query("scope == 'baseline'")
            matrix = data.pivot(index="measure", columns="scenario", values="pct").reindex(index=measures, columns=scenarios)
            counts = data.pivot(index="measure", columns="scenario", values="N").reindex_like(matrix)
            image = a.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
            for row in range(len(measures)):
                for column in range(len(scenarios)):
                    value, size = matrix.iat[row, column], counts.iat[row, column]
                    delta = value - matrix.iat[row, 0] if scenarios[0] == "current" else np.nan
                    text = "N/E" if pd.isna(value) else f"{value:.0f}% · N={size:.0f}"
                    if column and pd.notna(delta) and data.loc[data["scenario"].eq(scenarios[column]), "delta_pp"].notna().any():
                        text += f" · {delta:+.0f} pp"
                    a.text(column, row, text, ha="center", va="center", fontsize=6.2,
                           color="white" if value > 58 else "#17243a")
            a.set_yticks(range(len(measures)), measures, fontsize=8)
            fig.colorbar(image, ax=a, label="% de baselines")
        elif name == "laboratories":
            timing = tables["temporal_alignment"]
            for axis, scope in zip((a, *other), ("baseline", "visit")):
                data = timing.loc[timing["scope"].eq(scope)]
                for color, measure in zip(COLORS, (
                    "Analitos válidos por episodio", "Analitos con ESSDAI ≤14 d por episodio",
                    "Analitos con ESSDAI ≤30 d por episodio", "Analitos con ESSDAI ≤90 d por episodio",
                )):
                    stats = data.loc[data["measure"].eq(measure)].set_index("scenario").reindex(scenarios)
                    axis.plot(x, stats["median"].astype(float), color=color, marker="o", label=measure)
                    axis.fill_between(x, stats["p25"].astype(float), stats["p75"].astype(float), color=color, alpha=.10)
                axis.set(title=scope, ylabel="Analitos por episodio (mediana e IQR)")
                axis.legend(frameon=False, fontsize=7)
        for axis in axes.ravel():
            axis.set_xticks(x, scenarios, rotation=25, ha="right", fontsize=8)
        fig.suptitle(figure_paths()[name], fontsize=13)
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


def short_text(tables: dict[str, pd.DataFrame], state: str, warnings: list[str]) -> str:
    """Format the common scenario summary for a local text report."""
    summary = tables["scenario_summary"]
    modality = tables.get("modality_coverage", pd.DataFrame())
    pop = tables.get("population_baseline_summary", pd.DataFrame())
    lines = [f"Sensibilidad temporal de episodios clínicos | {state}", "",
             summary.reindex(columns=TABLE_COLUMNS).to_string(index=False)]
    if not modality.empty:
        view = modality.loc[modality["scope"].eq("baseline") & modality["measure"].isin(PRIORITY)]
        lines.extend(["", "Cobertura en baseline", view[["scenario", "measure", "n", "N", "pct"]].to_string(index=False)])
    if not pop.empty:
        view = pop.query("scope == 'baseline'").pivot(index="scenario", columns="category", values="n")
        lines.extend(["", "POP en baseline clínico", view.to_string()])
    lines.extend(["", *[f"Alerta: {warning}" for warning in warnings]])
    return "\n".join(lines) + "\n"


def write_html(
    path: Path, tables: dict[str, pd.DataFrame], state: str, warnings: list[str],
    figures: dict[str, Path],
) -> None:
    """Render a self-contained Plotly report with aggregate rows only."""
    compare = tables["scenario_summary"].reindex(columns=TABLE_COLUMNS).to_html(
        index=False, border=0, na_rep="N/E",
    )
    notice = "".join(f"<li>{html.escape(warning)}</li>" for warning in warnings)
    # Escape script-closing characters even when an input catalog has unusual names.
    payload = json.dumps(
        {name: json.loads(frame.to_json(orient="records")) for name, frame in tables.items()},
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    script = get_plotlyjs()
    gallery = []
    for name, source in figures.items():
        title = html.escape(figure_paths()[name])
        encoded = b64encode(source.read_bytes()).decode("ascii")
        gallery.append(f'<details><summary>{title}</summary><img alt="{title}" src="data:image/png;base64,{encoded}"></details>')
    page = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Sensibilidad temporal de episodios clínicos</title>
<style>
body{font:15px system-ui,sans-serif;color:#152744;margin:2rem auto;max-width:1120px;padding:0 1rem}
table{border-collapse:collapse;width:100%;font-size:.85rem} th,td{text-align:left;padding:.5rem;border-bottom:1px solid #dbe3ee}
label{display:inline-block;margin:0 .6rem .7rem 0}select,input{font:inherit;padding:.3rem;background:#f4f8fc;color:inherit;border:1px solid #a3b5cd}
#rows{overflow:auto;max-height:32rem}#plot{min-height:390px}
details{margin:.7rem 0}summary{cursor:pointer}img{max-width:100%;height:auto}
</style></head><body>
<h1>Sensibilidad temporal de episodios clínicos</h1>
<p>Estado <strong>__STATE__</strong>. La cobertura se calcula en la cohorte longitudinal fija.
Los umbrales de co-observación describen distancias entre mediciones, sin cambiar la elegibilidad.</p>
<ul>__NOTICE__</ul>
__COMPARE__
<h2>Explorar resultados agregados</h2>
<label>Tabla <select id="table"></select></label>
<label>Ámbito <select id="scope"></select></label>
<label>Escenario <select id="scenario"></select></label>
<label>Medida <select id="metric"></select></label>
<div id="plot"></div><div id="rows"></div>
__GALLERY__
<script>__PLOTLY__</script>
<script type="application/json" id="data">__DATA__</script>
<script>
const data = JSON.parse(document.querySelector('#data').textContent);
const $ = id => document.getElementById(id);
const select = (el, values, all = true) => {
  const old = el.value;
  el.replaceChildren();
  if (all) el.add(new Option('Todos', ''));
  values.forEach(value => el.add(new Option(value, value)));
  if ([...el.options].some(option => option.value === old)) el.value = old;
};
const unique = (rows, key) => [...new Set(rows.map(row => row[key]).filter(value => value != null))];
select($('table'), Object.keys(data), false);
$('table').value = 'modality_coverage';
let field;
function reset() {
  const rows = data[$('table').value] || [];
  field = ['measure','variable','analyte','category','candidate_pop','rule','check'].find(key => rows.some(row => key in row));
  select($('scope'), unique(rows, 'scope'));
  select($('scenario'), unique(rows, 'scenario'));
  select($('metric'), unique(rows, field));
  if ($('table').value === 'modality_coverage' && !$('metric').value) $('metric').value = 'ESSDAI válido';
  render();
}
function render() {
  const records = (data[$('table').value] || []).filter(row =>
    (!$('scope').value || row.scope === $('scope').value) &&
    (!$('scenario').value || row.scenario === $('scenario').value ||
      (row.scenario === 'current' && $('table').value !== 'scenario_qc')) &&
    (!$('metric').value || row[field] === $('metric').value));
  const chartRows = records.filter(row => row.pct != null || row.median != null);
  const groups = new Map();
  for (const row of chartRows) {
    const name = [row.scope, row[field], row.method, row.current_pop].filter(Boolean).join(' · ');
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(row);
  }
  const traces = [...groups].slice(0, 40).map(([name, rows]) => ({
    name, x: rows.map(row => row.scenario), y: rows.map(row => row.pct ?? row.median),
    customdata: rows.map(row => [row.n ?? row.n_observed, row.N, row.delta_pp ?? '—']),
    type: 'bar', hovertemplate: '%{x}<br>%{y:.2f}<br>n/N %{customdata[0]}/%{customdata[1]}<br>Δ pp %{customdata[2]}<extra>%{fullData.name}</extra>'
  }));
  Plotly.react('plot', traces, {barmode:'group',margin:{t:18,b:54},xaxis:{type:'category'},
    yaxis:{title:chartRows.some(row => row.pct != null) ? '%' : 'Mediana'}}, {responsive:true,displaylogo:false});
  const node = document.createElement('table'), keys = Object.keys(records[0] || {});
  const head = node.createTHead().insertRow();
  for (const key of keys) {const cell = document.createElement('th'); cell.textContent = key; head.append(cell);}
  const body = node.createTBody();
  for (const record of records.slice(0, 300)) {
    const row = body.insertRow();
    for (const key of keys) {
      const val = record[key];
      row.insertCell().textContent = typeof val === 'number' ? Number(val.toFixed(2)) : val ?? 'N/E';
    }
  }
  $('rows').replaceChildren();
  if (records.length > 300) $('rows').append(document.createTextNode('Primeras 300 filas. Usa los filtros o el CSV para ver el detalle.'));
  $('rows').append(node);
}
$('table').onchange = reset;
for (const id of ['scope','scenario','metric']) $(id).onchange = render;
reset();
</script></body></html>"""
    for marker, value in (("__STATE__", html.escape(state)), ("__NOTICE__", notice),
                          ("__COMPARE__", compare), ("__PLOTLY__", script), ("__DATA__", payload),
                          ("__GALLERY__", "".join(gallery))):
        page = page.replace(marker, value, 1)
    path.write_text(page, encoding="utf-8")
