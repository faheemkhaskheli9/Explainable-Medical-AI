"""XAI-017: offline, self-contained HTML research explanation viewer.

Renders aggregate tables, provenance, explicit limitations, and interactive case/failure
inspection from completed ``xai run`` directories without external network assets or
composite "trust scores". Research software only; never clinical decision support.
"""
import csv
import html
import json
from pathlib import Path

MAX_CASES_PER_RUN = 250


def _read_csv_rows(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if limit is not None and i >= limit:
                break
            rows.append(dict(row))
    return rows


def _is_failure_case(row: dict) -> bool:
    """Flag misclassified cases or infeasible/violated counterfactuals for failure triage."""
    if "valid_and_feasible" in row:
        return str(row.get("valid_and_feasible", "")).lower() != "true"
    if "label" in row and "probability" in row and row["label"] != "" and row["probability"] != "":
        try:
            pred = 1 if float(row["probability"]) >= 0.5 else 0
            return pred != int(row["label"])
        except ValueError:
            return False
    return False


def load_run_bundle(run_dir: Path, *, max_cases: int = MAX_CASES_PER_RUN) -> dict:
    """Load manifest, aggregate metrics, and bounded case records from a run directory."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "run.json"
    metrics_path = run_dir / "metrics.csv"
    cases_path = run_dir / "cases.csv"
    if not manifest_path.exists() or not metrics_path.exists():
        raise ValueError(f"run directory missing run.json or metrics.csv: {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("clinical_validation") is True:
        raise ValueError("viewer does not accept clinical_validation=True artifacts")
    metrics = _read_csv_rows(metrics_path)
    cases = _read_csv_rows(cases_path, limit=max_cases) if cases_path.exists() else []
    for c in cases:
        c["_is_failure"] = _is_failure_case(c)
    return {
        "name": run_dir.name,
        "experiment": manifest.get("config", {}).get("experiment", run_dir.name),
        "status": manifest.get("status", "unknown"),
        "git_commit": manifest.get("git_commit"),
        "config_sha256": manifest.get("config_sha256"),
        "python": manifest.get("python"),
        "duration_seconds": manifest.get("duration_seconds"),
        "limitations": manifest.get("limitations", []),
        "metric_rows": manifest.get("metric_rows", len(metrics)),
        "case_rows_total": manifest.get("case_rows", len(cases)),
        "case_rows_loaded": len(cases),
        "metrics": metrics,
        "cases": cases,
    }


def _safe_json_for_script(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=True).replace("</", "<\\/")


def build_viewer_html(bundles: list[dict], *, title: str = "Explainable Medical AI — Research Viewer") -> str:
    """Build a self-contained offline HTML document from loaded run bundles."""
    if not bundles:
        raise ValueError("at least one run bundle is required")
    payload = _safe_json_for_script(bundles)
    escaped_title = html.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>
  :root {{
    --bg: #f7f8fa; --card: #ffffff; --ink: #1a202c; --muted: #556070;
    --border: #d9e0e8; --accent: #1d4ed8; --warn-bg: #fff8e6; --warn-border: #d97706;
    --pos: #0f766e; --neg: #b91c1c; --bad-bg: #fef2f2;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.45; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 1.25rem 1.5rem; }}
  header h1 {{ margin: 0 0 0.3rem; font-size: 1.25rem; }}
  header p {{ margin: 0; font-size: 0.9rem; color: #cbd5e1; }}
  main {{ max-width: 1200px; margin: 1.25rem auto; padding: 0 1rem 2rem; }}
  .banner {{ background: var(--warn-bg); border-left: 4px solid var(--warn-border); padding: 0.85rem 1rem; border-radius: 4px; margin-bottom: 1rem; font-size: 0.9rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.25rem; margin-bottom: 1rem; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; margin-bottom: 0.75rem; }}
  label {{ font-size: 0.85rem; color: var(--muted); display: flex; align-items: center; gap: 0.35rem; }}
  select, input[type="checkbox"] {{ font-size: 0.85rem; padding: 0.25rem 0.45rem; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.5rem; font-size: 0.82rem; color: var(--muted); margin-bottom: 0.75rem; }}
  .meta-grid strong {{ color: var(--ink); }}
  ul.limits {{ margin: 0.35rem 0 0; padding-left: 1.2rem; font-size: 0.85rem; color: var(--muted); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ text-align: left; padding: 0.4rem 0.55rem; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ background: #f1f5f9; font-weight: 600; position: sticky; top: 0; }}
  tr.fail-row {{ background: var(--bad-bg); }}
  .badge {{ display: inline-block; padding: 0.1rem 0.4rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }}
  .badge-ok {{ background: #dcfce7; color: #166534; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  .attr-bar {{ display: flex; align-items: center; gap: 0.4rem; font-size: 0.78rem; margin: 2px 0; }}
  .attr-label {{ width: 90px; color: var(--muted); }}
  .bar-track {{ width: 120px; height: 8px; background: #e2e8f0; border-radius: 4px; overflow: hidden; }}
  .bar-fill-pos {{ height: 100%; background: var(--pos); }}
  .bar-fill-neg {{ height: 100%; background: var(--neg); }}
</style>
</head>
<body>
<header>
  <h1>{escaped_title}</h1>
  <p>Offline research comparison of attributions, negative controls, and counterfactual constraints. No composite trust score.</p>
</header>
<main>
  <div class="banner">
    <strong>Research software only — not clinical decision support.</strong>
    Explanations and counterfactuals shown here measure model behavior on synthetic or local research datasets, carry uncertainty, and must never be interpreted as causal effects or treatment advice.
  </div>

  <div class="card">
    <div class="controls">
      <label>Run: <select id="runSelect"></select></label>
      <label>Environment: <select id="envSelect"></select></label>
      <label>Model: <select id="modelSelect"></select></label>
      <label>Method: <select id="methodSelect"></select></label>
      <label><input type="checkbox" id="failOnly"> Show failure / infeasible cases only</label>
    </div>
    <div id="provenance" class="meta-grid"></div>
    <details open>
      <summary style="font-size:0.88rem;font-weight:600;cursor:pointer;">Recorded limitations &amp; uncertainty caveats</summary>
      <ul id="limits" class="limits"></ul>
    </details>
  </div>

  <div class="card">
    <h2 style="margin:0 0 0.5rem;font-size:1rem;">Aggregate metrics (reported separately)</h2>
    <div class="table-wrap"><table id="metricsTable"></table></div>
  </div>

  <div class="card">
    <h2 style="margin:0 0 0.5rem;font-size:1rem;">Case &amp; failure inspector <span id="caseCount" style="font-weight:400;color:var(--muted);font-size:0.85rem;"></span></h2>
    <div class="table-wrap"><table id="casesTable"></table></div>
  </div>
</main>
<script>
const BUNDLES = {payload};
const runSel = document.getElementById("runSelect");
const envSel = document.getElementById("envSelect");
const modelSel = document.getElementById("modelSelect");
const methodSel = document.getElementById("methodSelect");
const failOnly = document.getElementById("failOnly");

function fillSelect(el, values) {{
  el.innerHTML = "";
  const all = document.createElement("option");
  all.value = "__all__"; all.textContent = "All";
  el.appendChild(all);
  values.forEach(v => {{
    const o = document.createElement("option");
    o.value = v; o.textContent = v;
    el.appendChild(o);
  }});
}}

function uniqueVals(rows, key) {{
  return [...new Set(rows.map(r => r[key]).filter(v => v !== undefined && v !== ""))];
}}

function fmt(v) {{
  if (v === null || v === undefined || v === "") return "—";
  const n = Number(v);
  if (!Number.isNaN(n) && String(v).trim() !== "" && typeof v !== "boolean") {{
    return Number.isInteger(n) ? String(n) : n.toFixed(4);
  }}
  return String(v);
}}

function renderAttrBars(row, attrKeys) {{
  const maxAbs = Math.max(1e-6, ...attrKeys.map(k => Math.abs(Number(row[k]) || 0)));
  const wrap = document.createElement("div");
  attrKeys.forEach(k => {{
    const val = Number(row[k]) || 0;
    const pct = Math.min(100, Math.round(Math.abs(val) / maxAbs * 100));
    const line = document.createElement("div");
    line.className = "attr-bar";
    line.innerHTML = `<span class="attr-label">${{k.replace("attr_", "")}}</span>` +
      `<span class="bar-track"><span class="${{val >= 0 ? "bar-fill-pos" : "bar-fill-neg"}}" style="display:block;width:${{pct}}%"></span></span>` +
      `<span>${{val.toFixed(3)}}</span>`;
    wrap.appendChild(line);
  }});
  return wrap;
}}

function renderTable(tableEl, rows, isCases) {{
  tableEl.innerHTML = "";
  if (!rows.length) {{
    tableEl.innerHTML = "<tr><td>No matching rows.</td></tr>";
    return;
  }}
  const allKeys = Object.keys(rows[0]).filter(k => !k.startsWith("_"));
  const attrKeys = isCases ? allKeys.filter(k => k.startsWith("attr_")) : [];
  const cols = isCases ? allKeys.filter(k => !k.startsWith("attr_")) : allKeys;
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  cols.forEach(c => {{ const th = document.createElement("th"); th.textContent = c; hr.appendChild(th); }});
  if (attrKeys.length) {{ const th = document.createElement("th"); th.textContent = "attributions"; hr.appendChild(th); }}
  thead.appendChild(hr);
  tableEl.appendChild(thead);

  const tbody = document.createElement("tbody");
  rows.forEach(r => {{
    const tr = document.createElement("tr");
    if (isCases && r._is_failure) tr.className = "fail-row";
    cols.forEach(c => {{
      const td = document.createElement("td");
      if (c === "valid_and_feasible") {{
        const ok = String(r[c]).toLowerCase() === "true";
        td.innerHTML = `<span class="badge ${{ok ? "badge-ok" : "badge-fail"}}">${{ok ? "valid+feasible" : "failed"}}</span>`;
      }} else {{
        td.textContent = fmt(r[c]);
      }}
      tr.appendChild(td);
    }});
    if (attrKeys.length) {{
      const td = document.createElement("td");
      td.appendChild(renderAttrBars(r, attrKeys));
      tr.appendChild(td);
    }}
    tbody.appendChild(tr);
  }});
  tableEl.appendChild(tbody);
}}

function render() {{
  const b = BUNDLES[Number(runSel.value)];
  document.getElementById("provenance").innerHTML = [
    `<div><strong>Experiment:</strong> ${{b.experiment}}</div>`,
    `<div><strong>Status:</strong> ${{b.status}}</div>`,
    `<div><strong>Git commit:</strong> ${{(b.git_commit || "unknown").slice(0, 10)}}</div>`,
    `<div><strong>Config SHA256:</strong> ${{(b.config_sha256 || "unknown").slice(0, 12)}}</div>`,
    `<div><strong>Cases loaded:</strong> ${{b.case_rows_loaded}} / ${{b.case_rows_total}}</div>`,
  ].join("");
  const ul = document.getElementById("limits");
  ul.innerHTML = "";
  (b.limitations || []).forEach(l => {{ const li = document.createElement("li"); li.textContent = l; ul.appendChild(li); }});

  const match = r =>
    (envSel.value === "__all__" || r.environment === envSel.value) &&
    (modelSel.value === "__all__" || r.model === modelSel.value) &&
    (methodSel.value === "__all__" || r.method === methodSel.value);

  renderTable(document.getElementById("metricsTable"), b.metrics.filter(match), false);
  const filteredCases = b.cases.filter(r => match(r) && (!failOnly.checked || r._is_failure));
  document.getElementById("caseCount").textContent = `(${{filteredCases.length}} shown)`;
  renderTable(document.getElementById("casesTable"), filteredCases, true);
}}

function selectRun() {{
  const b = BUNDLES[Number(runSel.value)];
  fillSelect(envSel, uniqueVals(b.metrics, "environment"));
  fillSelect(modelSel, uniqueVals(b.metrics, "model"));
  fillSelect(methodSel, uniqueVals(b.metrics, "method"));
  render();
}}

BUNDLES.forEach((b, i) => {{
  const o = document.createElement("option");
  o.value = String(i); o.textContent = `${{b.name}} (${{b.experiment}})`;
  runSel.appendChild(o);
}});
runSel.addEventListener("change", selectRun);
[envSel, modelSel, methodSel, failOnly].forEach(el => el.addEventListener("change", render));
selectRun();
</script>
</body>
</html>
"""


def render_viewer(run_dirs: list[Path], output_html: Path, *, title: str = "Explainable Medical AI — Research Viewer") -> Path:
    """Load completed run directories and write a fresh self-contained HTML viewer."""
    output_html = Path(output_html)
    if output_html.exists():
        raise FileExistsError(f"refusing to overwrite existing viewer file: {output_html}")
    bundles = [load_run_bundle(Path(d)) for d in run_dirs]
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(build_viewer_html(bundles, title=title), encoding="utf-8")
    return output_html
