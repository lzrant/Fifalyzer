import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  FileUp,
  Gauge,
  LineChart,
  Play,
  RefreshCcw,
  Save,
  Search,
  Shield,
  SlidersHorizontal,
  Table2,
  Upload,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const DEMO_ROWS = [
  { player: "Bukayo Saka", team: "Arsenal", position: "RW", age: 24, overall: 86, potential: 90, value_eur: 110000000, wage_eur: 160000, pace: 85, shooting: 82, passing: 81, dribbling: 88, defending: 60, physic: 70 },
  { player: "Martin Odegaard", team: "Arsenal", position: "CM", age: 27, overall: 88, potential: 89, value_eur: 92000000, wage_eur: 190000, pace: 72, shooting: 81, passing: 89, dribbling: 87, defending: 67, physic: 68 },
  { player: "William Saliba", team: "Arsenal", position: "CB", age: 25, overall: 87, potential: 91, value_eur: 96000000, wage_eur: 140000, pace: 79, shooting: 45, passing: 76, dribbling: 75, defending: 88, physic: 84 },
  { player: "Erling Haaland", team: "Manchester City", position: "ST", age: 26, overall: 91, potential: 94, value_eur: 180000000, wage_eur: 300000, pace: 89, shooting: 93, passing: 66, dribbling: 81, defending: 45, physic: 88 },
  { player: "Phil Foden", team: "Manchester City", position: "CAM", age: 26, overall: 88, potential: 90, value_eur: 118000000, wage_eur: 210000, pace: 82, shooting: 84, passing: 86, dribbling: 91, defending: 58, physic: 64 },
  { player: "Rodri", team: "Manchester City", position: "CDM", age: 30, overall: 90, potential: 90, value_eur: 108000000, wage_eur: 240000, pace: 66, shooting: 80, passing: 86, dribbling: 84, defending: 87, physic: 85 },
  { player: "Mohamed Salah", team: "Liverpool", position: "RW", age: 34, overall: 89, potential: 89, value_eur: 62000000, wage_eur: 270000, pace: 87, shooting: 88, passing: 82, dribbling: 89, defending: 47, physic: 75 },
  { player: "Virgil van Dijk", team: "Liverpool", position: "CB", age: 35, overall: 88, potential: 88, value_eur: 42000000, wage_eur: 220000, pace: 76, shooting: 60, passing: 72, dribbling: 72, defending: 89, physic: 86 },
  { player: "Dominik Szoboszlai", team: "Liverpool", position: "CM", age: 25, overall: 84, potential: 88, value_eur: 76000000, wage_eur: 150000, pace: 81, shooting: 83, passing: 86, dribbling: 85, defending: 64, physic: 75 },
  { player: "Son Heung-min", team: "Tottenham", position: "LW", age: 34, overall: 87, potential: 87, value_eur: 39000000, wage_eur: 180000, pace: 85, shooting: 88, passing: 81, dribbling: 86, defending: 45, physic: 70 },
  { player: "James Maddison", team: "Tottenham", position: "CAM", age: 29, overall: 84, potential: 84, value_eur: 52000000, wage_eur: 145000, pace: 73, shooting: 82, passing: 86, dribbling: 84, defending: 56, physic: 66 },
  { player: "Micky van de Ven", team: "Tottenham", position: "CB", age: 25, overall: 83, potential: 88, value_eur: 65000000, wage_eur: 115000, pace: 88, shooting: 41, passing: 70, dribbling: 73, defending: 84, physic: 82 },
];

const INITIAL_FORM = {
  home_team: "Arsenal",
  away_team: "Manchester City",
  home_recent_form_score: 0.78,
  away_recent_form_score: 0.81,
  h2h_win_rate_home: 0.42,
  home_avg_goals_scored: 2,
  away_avg_goals_conceded: 0.8,
  home_squad_fifa_avg: 87,
  away_squad_fifa_avg: 89.67,
  home_key_player_out: false,
  away_key_player_out: false,
  home_days_since_last_match: 6,
  away_days_since_last_match: 4,
  home_xg_per_game_rolling: 1.92,
  away_xga_per_game_rolling: 0.86,
  home_formation: "4-3-3",
  away_formation: "3-2-4-1",
  include_live_state: false,
  minute: 62,
  home_goals: 1,
  away_goals: 1,
};

const FEATURE_FIELDS = [
  ["home_recent_form_score", "Home form", 0, 1, 0.01],
  ["away_recent_form_score", "Away form", 0, 1, 0.01],
  ["h2h_win_rate_home", "Home H2H rate", 0, 1, 0.01],
  ["home_avg_goals_scored", "Home goals scored", 0, 6, 0.1],
  ["away_avg_goals_conceded", "Away goals conceded", 0, 6, 0.1],
  ["home_squad_fifa_avg", "Home FIFA avg", 0, 99, 0.1],
  ["away_squad_fifa_avg", "Away FIFA avg", 0, 99, 0.1],
  ["home_days_since_last_match", "Home rest days", 0, 30, 1],
  ["away_days_since_last_match", "Away rest days", 0, 30, 1],
  ["home_xg_per_game_rolling", "Home xG", 0, 5, 0.01],
  ["away_xga_per_game_rolling", "Away xGA", 0, 5, 0.01],
];

function App() {
  const fileInputRef = useRef(null);
  const [rows, setRows] = useState(DEMO_ROWS);
  const [datasetName, setDatasetName] = useState("demo_fifa_stats.csv");
  const [importError, setImportError] = useState("");
  const [query, setQuery] = useState("");
  const [form, setForm] = useState(INITIAL_FORM);
  const [prediction, setPrediction] = useState(null);
  const [apiStatus, setApiStatus] = useState("idle");
  const [apiError, setApiError] = useState("");

  const report = useMemo(() => analyzeRows(rows), [rows]);
  const filteredPlayers = useMemo(() => {
    const term = query.trim().toLowerCase();
    return rows
      .filter((row) => !term || `${row.player} ${row.team} ${row.position}`.toLowerCase().includes(term))
      .sort((a, b) => b.overall - a.overall)
      .slice(0, 60);
  }, [query, rows]);

  useEffect(() => {
    syncTeamRatings(report.teams);
  }, [report.teams.length]);

  async function runPrediction() {
    setApiStatus("loading");
    setApiError("");
    try {
      const payload = {
        ...form,
        minute: form.include_live_state ? Number(form.minute) : null,
        home_goals: form.include_live_state ? Number(form.home_goals) : null,
        away_goals: form.include_live_state ? Number(form.away_goals) : null,
      };
      const result = await fetchJson("/predict/custom", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setPrediction(result);
      setApiStatus("ready");
    } catch (error) {
      setApiError(error.message);
      setApiStatus("error");
    }
  }

  async function importCsv(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setImportError("");
    try {
      const text = await file.text();
      const imported = parseCsv(text).map(normalizeRow).filter(isValidPlayerRow);
      if (!imported.length) {
        throw new Error("No valid FIFA player rows found.");
      }
      setRows(imported);
      setDatasetName(file.name);
      setQuery("");
    } catch (error) {
      setImportError(error.message);
    } finally {
      event.target.value = "";
    }
  }

  function syncTeamRatings(teams) {
    if (!teams.length) return;
    const home = teams.find((team) => team.team === form.home_team) || teams[0];
    const away = teams.find((team) => team.team === form.away_team && team.team !== home.team) || teams.find((team) => team.team !== home.team) || teams[0];
    setForm((current) => ({
      ...current,
      home_team: home.team,
      away_team: away.team,
      home_squad_fifa_avg: home.avg_overall,
      away_squad_fifa_avg: away.avg_overall,
    }));
  }

  function updateField(field, value) {
    setForm((current) => ({ ...current, [field]: value }));
  }

  function pickTeam(side, teamName) {
    const team = report.teams.find((row) => row.team === teamName);
    setForm((current) => ({
      ...current,
      [`${side}_team`]: teamName,
      [`${side}_squad_fifa_avg`]: team?.avg_overall ?? current[`${side}_squad_fifa_avg`],
    }));
  }

  return (
    <main>
      <header className="app-header">
        <div>
          <p className="eyebrow">Futlyzer</p>
          <h1>Match Analysis Console</h1>
        </div>
        <div className="header-actions">
          <input ref={fileInputRef} className="file-input" type="file" accept=".csv,text/csv" onChange={importCsv} />
          <button className="icon-button" type="button" title="Import CSV" onClick={() => fileInputRef.current?.click()}>
            <Upload size={18} />
            <span>Import CSV</span>
          </button>
          <button className="icon-button subtle" type="button" title="Reset demo data" onClick={() => { setRows(DEMO_ROWS); setDatasetName("demo_fifa_stats.csv"); setImportError(""); }}>
            <RefreshCcw size={18} />
            <span>Reset</span>
          </button>
        </div>
      </header>

      <section className="shell">
        <aside className="sidebar">
          <PanelTitle icon={<Database size={18} />} title="Dataset" />
          <div className="dataset-chip">
            <FileUp size={16} />
            <div>
              <strong>{datasetName}</strong>
              <span>{report.kpis.players} rows loaded</span>
            </div>
          </div>
          {importError && <Notice tone="bad" icon={<AlertTriangle size={16} />} text={importError} />}
          <div className="kpi-grid">
            <Kpi label="Teams" value={report.kpis.teams} />
            <Kpi label="Avg OVR" value={report.kpis.avgOverall} />
            <Kpi label="Potential" value={report.kpis.avgPotential} />
            <Kpi label="Value" value={formatMoney(report.kpis.totalValue)} />
          </div>

          <PanelTitle icon={<Shield size={18} />} title="Teams" />
          <label>
            Home
            <select value={form.home_team} onChange={(event) => pickTeam("home", event.target.value)}>
              {report.teams.map((team) => <option key={team.team} value={team.team}>{team.team}</option>)}
            </select>
          </label>
          <label>
            Away
            <select value={form.away_team} onChange={(event) => pickTeam("away", event.target.value)}>
              {report.teams.map((team) => <option key={team.team} value={team.team}>{team.team}</option>)}
            </select>
          </label>

          <button className="primary-button" type="button" onClick={runPrediction} disabled={apiStatus === "loading" || form.home_team === form.away_team}>
            <Play size={17} />
            <span>{apiStatus === "loading" ? "Analyzing" : "Analyze Match"}</span>
          </button>
          {form.home_team === form.away_team && <Notice tone="warn" icon={<AlertTriangle size={16} />} text="Choose two different teams." />}
          {apiError && <Notice tone="bad" icon={<AlertTriangle size={16} />} text={apiError} />}
        </aside>

        <section className="content">
          <section className="model-grid">
            <article className="tool-panel feature-panel">
              <PanelTitle icon={<SlidersHorizontal size={19} />} title="Model Inputs" />
              <div className="team-name-grid">
                <label>
                  Home name
                  <input value={form.home_team} onChange={(event) => updateField("home_team", event.target.value)} />
                </label>
                <label>
                  Away name
                  <input value={form.away_team} onChange={(event) => updateField("away_team", event.target.value)} />
                </label>
                <label>
                  Home formation
                  <input value={form.home_formation} onChange={(event) => updateField("home_formation", event.target.value)} />
                </label>
                <label>
                  Away formation
                  <input value={form.away_formation} onChange={(event) => updateField("away_formation", event.target.value)} />
                </label>
              </div>
              <div className="feature-grid">
                {FEATURE_FIELDS.map(([field, label, min, max, step]) => (
                  <NumberField
                    key={field}
                    field={field}
                    label={label}
                    min={min}
                    max={max}
                    step={step}
                    value={form[field]}
                    onChange={updateField}
                  />
                ))}
              </div>
              <div className="toggle-row">
                <label className="check-label">
                  <input type="checkbox" checked={form.home_key_player_out} onChange={(event) => updateField("home_key_player_out", event.target.checked)} />
                  Home key player out
                </label>
                <label className="check-label">
                  <input type="checkbox" checked={form.away_key_player_out} onChange={(event) => updateField("away_key_player_out", event.target.checked)} />
                  Away key player out
                </label>
                <label className="check-label">
                  <input type="checkbox" checked={form.include_live_state} onChange={(event) => updateField("include_live_state", event.target.checked)} />
                  Live state
                </label>
              </div>
              {form.include_live_state && (
                <div className="live-grid">
                  <NumberField field="minute" label="Minute" min={0} max={130} step={1} value={form.minute} onChange={updateField} />
                  <NumberField field="home_goals" label="Home goals" min={0} max={20} step={1} value={form.home_goals} onChange={updateField} />
                  <NumberField field="away_goals" label="Away goals" min={0} max={20} step={1} value={form.away_goals} onChange={updateField} />
                </div>
              )}
            </article>

            <article className="tool-panel prediction-panel">
              <PanelTitle icon={<Gauge size={19} />} title="Prediction" />
              {!prediction && <EmptyState icon={<Activity size={28} />} title="Ready" text="Run a match analysis." />}
              {prediction && (
                <>
                  <div className="prediction-head">
                    <div>
                      <span>{prediction.home_team} vs {prediction.away_team}</span>
                      <strong>{prediction.predicted_scoreline}</strong>
                    </div>
                    <StatusBadge prediction={prediction} />
                  </div>
                  <div className="probability-bars">
                    <Probability label="Home" value={prediction.probabilities.home_win} tone="home" />
                    <Probability label="Draw" value={prediction.probabilities.draw} tone="draw" />
                    <Probability label="Away" value={prediction.probabilities.away_win} tone="away" />
                  </div>
                  <p className="summary">{prediction.analyst_summary}</p>
                  <div className="driver-stack">
                    {prediction.drivers.map((driver) => <span key={driver}>{driver}</span>)}
                  </div>
                </>
              )}
            </article>
          </section>

          <section className="report-grid">
            <article className="tool-panel wide-panel">
              <PanelTitle icon={<BarChart3 size={19} />} title="Squad Strength" />
              <div className="chart-area">
                <ResponsiveContainer width="100%" height={260}>
                  <ComposedChart data={report.teams}>
                    <CartesianGrid stroke="#e8ece8" vertical={false} />
                    <XAxis dataKey="team" tick={{ fontSize: 12 }} />
                    <YAxis yAxisId="rating" domain={[60, 95]} tick={{ fontSize: 12 }} />
                    <YAxis yAxisId="value" orientation="right" tickFormatter={compactMoney} tick={{ fontSize: 12 }} />
                    <Tooltip formatter={(value, name) => name === "totalValue" ? formatMoney(value) : value} />
                    <Legend />
                    <Bar yAxisId="rating" dataKey="avgOverall" name="Avg overall" radius={[4, 4, 0, 0]} fill="#176d5d" />
                    <Line yAxisId="value" dataKey="totalValue" name="Total value" stroke="#b45309" strokeWidth={2} dot />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </article>

            <article className="tool-panel">
              <PanelTitle icon={<LineChart size={19} />} title="Value Map" />
              <div className="chart-area compact-chart">
                <ResponsiveContainer width="100%" height={240}>
                  <ScatterChart>
                    <CartesianGrid stroke="#e8ece8" />
                    <XAxis type="number" dataKey="overall" name="Overall" domain={[60, 95]} tick={{ fontSize: 12 }} />
                    <YAxis type="number" dataKey="value_eur" name="Value" tickFormatter={compactMoney} tick={{ fontSize: 12 }} />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} formatter={(value, name) => name === "Value" ? formatMoney(value) : value} />
                    <Scatter data={report.topPlayers} name="Players">
                      {report.topPlayers.map((entry) => <Cell key={`${entry.player}-${entry.team}`} fill={entry.age <= 25 ? "#2563eb" : "#7c3aed"} />)}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </article>

            <article className="tool-panel">
              <PanelTitle icon={<Save size={19} />} title="Shortlist" />
              <div className="shortlist">
                {report.opportunities.map((player) => (
                  <div className="shortlist-row" key={`${player.player}-${player.team}`}>
                    <div>
                      <strong>{player.player}</strong>
                      <span>{player.team} · {player.position} · {player.age}</span>
                    </div>
                    <b>{player.valueScore}</b>
                  </div>
                ))}
              </div>
            </article>

            <article className="tool-panel players-panel">
              <div className="table-toolbar">
                <PanelTitle icon={<Table2 size={19} />} title="Players" />
                <label className="search-box">
                  <Search size={16} />
                  <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search" />
                </label>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Player</th>
                      <th>Team</th>
                      <th>Pos</th>
                      <th>Age</th>
                      <th>OVR</th>
                      <th>POT</th>
                      <th>Value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPlayers.map((player) => (
                      <tr key={`${player.player}-${player.team}`}>
                        <td>{player.player}</td>
                        <td>{player.team}</td>
                        <td>{player.position}</td>
                        <td>{player.age}</td>
                        <td>{player.overall}</td>
                        <td>{player.potential}</td>
                        <td>{formatMoney(player.value_eur)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          </section>
        </section>
      </section>
    </main>
  );
}

function PanelTitle({ icon, title }) {
  return (
    <div className="panel-title">
      {icon}
      <h2>{title}</h2>
    </div>
  );
}

function Kpi({ label, value }) {
  return (
    <div className="kpi">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function NumberField({ field, label, min, max, step, value, onChange }) {
  return (
    <label>
      {label}
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={value ?? ""}
        onChange={(event) => onChange(field, Number(event.target.value))}
      />
    </label>
  );
}

function Probability({ label, value, tone }) {
  const pct = Math.round(value * 100);
  return (
    <div className="probability">
      <div>
        <span>{label}</span>
        <strong>{pct}%</strong>
      </div>
      <div className="bar-track">
        <div className={`bar-fill ${tone}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function StatusBadge({ prediction }) {
  if (prediction.insufficient_data) {
    return <span className="badge warn"><AlertTriangle size={15} /> Partial data</span>;
  }
  return <span className="badge ok"><CheckCircle2 size={15} /> Complete</span>;
}

function Notice({ icon, text, tone }) {
  return <div className={`notice ${tone}`}>{icon}<span>{text}</span></div>;
}

function EmptyState({ icon, title, text }) {
  return (
    <div className="empty-state">
      {icon}
      <strong>{title}</strong>
      <span>{text}</span>
    </div>
  );
}

async function fetchJson(path, options) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `API request failed: ${response.status}`);
  }
  return response.json();
}

function analyzeRows(rows) {
  const valid = rows.filter(isValidPlayerRow);
  const teams = Object.values(groupBy(valid, "team")).map((teamRows) => {
    const topPlayer = [...teamRows].sort((a, b) => b.overall - a.overall)[0];
    return {
      team: teamRows[0].team,
      players: teamRows.length,
      avgOverall: round(avg(teamRows, "overall"), 2),
      avgPotential: round(avg(teamRows, "potential"), 2),
      avgAge: round(avg(teamRows, "age"), 2),
      totalValue: sum(teamRows, "value_eur"),
      topPlayer: topPlayer?.player || "",
    };
  }).sort((a, b) => b.avgOverall - a.avgOverall);

  const topPlayers = [...valid].sort((a, b) => b.overall - a.overall).slice(0, 80);
  const opportunities = [...valid]
    .map((player) => ({ ...player, valueScore: round((player.potential - player.overall) * 3 + (99 - player.age) * 0.05 + 10 / Math.log10(Math.max(player.value_eur, 1) + 10), 2) }))
    .filter((player) => player.potential - player.overall >= 4 && player.age <= 25)
    .sort((a, b) => b.valueScore - a.valueScore)
    .slice(0, 8);

  return {
    kpis: {
      players: valid.length,
      teams: teams.length,
      avgOverall: round(avg(valid, "overall"), 1),
      avgPotential: round(avg(valid, "potential"), 1),
      totalValue: sum(valid, "value_eur"),
    },
    teams,
    topPlayers,
    opportunities,
  };
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    const next = text[index + 1];
    if (char === "\"" && quoted && next === "\"") {
      cell += "\"";
      index += 1;
    } else if (char === "\"") {
      quoted = !quoted;
    } else if (char === "," && !quoted) {
      row.push(cell);
      cell = "";
    } else if ((char === "\n" || char === "\r") && !quoted) {
      if (char === "\r" && next === "\n") index += 1;
      row.push(cell);
      if (row.some((value) => value.trim())) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += char;
    }
  }
  row.push(cell);
  if (row.some((value) => value.trim())) rows.push(row);
  const headers = rows.shift()?.map((header) => canonicalHeader(header)) || [];
  return rows.map((values) => Object.fromEntries(headers.map((header, index) => [header, values[index] ?? ""])));
}

function normalizeRow(row) {
  return {
    player: cleanText(row.player || row.name || row.longname),
    team: cleanText(row.team || row.club),
    position: cleanText(row.position || row.positions || row.bestposition),
    age: parseNumber(row.age),
    overall: parseNumber(row.overall || row.ova),
    potential: parseNumber(row.potential || row.pot),
    value_eur: parseMoney(row.value_eur || row.valueeur || row.value),
    wage_eur: parseMoney(row.wage_eur || row.wageeur || row.wage),
    pace: parseNumber(row.pace || row.pac),
    shooting: parseNumber(row.shooting || row.sho),
    passing: parseNumber(row.passing || row.pas),
    dribbling: parseNumber(row.dribbling || row.dri),
    defending: parseNumber(row.defending || row.def),
    physic: parseNumber(row.physic || row.phy || row.physical),
  };
}

function canonicalHeader(value) {
  return String(value || "").trim().toLowerCase().replace(/[^a-z0-9]/g, "");
}

function cleanText(value) {
  return String(value || "").trim();
}

function parseNumber(value) {
  const number = Number(String(value ?? "").replace(/,/g, "").replace("%", "").trim());
  return Number.isFinite(number) ? number : 0;
}

function parseMoney(value) {
  const raw = String(value ?? "").replace(/[,€$£]/g, "").trim();
  if (!raw || raw === "-") return 0;
  const suffix = raw.slice(-1).toLowerCase();
  const numeric = Number(suffix === "m" || suffix === "k" ? raw.slice(0, -1) : raw);
  if (!Number.isFinite(numeric)) return 0;
  if (suffix === "m") return numeric * 1_000_000;
  if (suffix === "k") return numeric * 1_000;
  return numeric;
}

function isValidPlayerRow(row) {
  return Boolean(row.player && row.team && row.position && row.age >= 15 && row.age <= 50 && row.overall >= 0 && row.overall <= 99 && row.potential >= 0 && row.potential <= 99);
}

function groupBy(rows, key) {
  return rows.reduce((groups, row) => {
    const value = row[key] || "Unknown";
    groups[value] = groups[value] || [];
    groups[value].push(row);
    return groups;
  }, {});
}

function avg(rows, key) {
  return rows.length ? sum(rows, key) / rows.length : 0;
}

function sum(rows, key) {
  return rows.reduce((total, row) => total + Number(row[key] || 0), 0);
}

function round(value, places) {
  const factor = 10 ** places;
  return Math.round(value * factor) / factor;
}

function compactMoney(value) {
  if (value >= 1_000_000_000) return `€${round(value / 1_000_000_000, 1)}B`;
  if (value >= 1_000_000) return `€${round(value / 1_000_000, 1)}M`;
  if (value >= 1_000) return `€${round(value / 1_000, 1)}K`;
  return `€${value}`;
}

function formatMoney(value) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "EUR",
    maximumFractionDigits: 0,
  }).format(value || 0);
}

createRoot(document.getElementById("root")).render(<App />);
