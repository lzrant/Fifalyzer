import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  BarChart3,
  CalendarDays,
  CircleAlert,
  Gauge,
  Play,
  Shield,
  Trophy,
  UserRound,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const TEAMS = [
  { id: "ars", name: "Arsenal" },
  { id: "mci", name: "Manchester City" },
  { id: "liv", name: "Liverpool" },
  { id: "tot", name: "Tottenham" },
];

function App() {
  const [homeTeam, setHomeTeam] = useState("ars");
  const [awayTeam, setAwayTeam] = useState("mci");
  const [prediction, setPrediction] = useState(null);
  const [fixtures, setFixtures] = useState([]);
  const [standings, setStandings] = useState([]);
  const [player, setPlayer] = useState(null);
  const [liveMinute, setLiveMinute] = useState(62);
  const [liveHomeGoals, setLiveHomeGoals] = useState(1);
  const [liveAwayGoals, setLiveAwayGoals] = useState(1);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    loadPrediction(false);
    fetchJson("/fixtures").then(setFixtures);
    fetchJson("/standings").then(setStandings);
    fetchJson("/player/saka").then(setPlayer);
  }, []);

  async function loadPrediction(includeLiveState) {
    setLoading(true);
    const payload = {
      home_team_id: homeTeam,
      away_team_id: awayTeam,
      include_live_state: includeLiveState,
      minute: includeLiveState ? liveMinute : null,
      home_goals: includeLiveState ? liveHomeGoals : null,
      away_goals: includeLiveState ? liveAwayGoals : null,
    };
    const result = await fetchJson("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    setPrediction(result);
    setLoading(false);
  }

  const probabilityRows = useMemo(() => {
    if (!prediction) return [];
    return [
      { name: "Home", value: Math.round(prediction.probabilities.home_win * 100) },
      { name: "Draw", value: Math.round(prediction.probabilities.draw * 100) },
      { name: "Away", value: Math.round(prediction.probabilities.away_win * 100) },
    ];
  }, [prediction]);

  return (
    <main>
      <header className="topbar">
        <div>
          <p className="eyebrow">Football AI Analyzer</p>
          <h1>Futlyzer</h1>
        </div>
        <div className="status-pill">
          <Activity size={16} />
          <span>{prediction ? `Confidence ${(prediction.confidence_score * 100).toFixed(0)}%` : "Loading"}</span>
        </div>
      </header>

      <section className="workspace">
        <aside className="control-panel">
          <div className="panel-title">
            <Shield size={18} />
            <h2>Matchup</h2>
          </div>
          <label>
            Home team
            <select value={homeTeam} onChange={(event) => setHomeTeam(event.target.value)}>
              {TEAMS.map((team) => (
                <option key={team.id} value={team.id}>{team.name}</option>
              ))}
            </select>
          </label>
          <label>
            Away team
            <select value={awayTeam} onChange={(event) => setAwayTeam(event.target.value)}>
              {TEAMS.filter((team) => team.id !== homeTeam).map((team) => (
                <option key={team.id} value={team.id}>{team.name}</option>
              ))}
            </select>
          </label>
          <button className="primary-button" onClick={() => loadPrediction(false)} disabled={loading}>
            <Play size={16} />
            Run prediction
          </button>

          <div className="divider" />

          <div className="panel-title">
            <Gauge size={18} />
            <h2>Live State</h2>
          </div>
          <label>
            Minute
            <input type="number" min="0" max="130" value={liveMinute} onChange={(event) => setLiveMinute(Number(event.target.value))} />
          </label>
          <div className="score-grid">
            <label>
              Home
              <input type="number" min="0" value={liveHomeGoals} onChange={(event) => setLiveHomeGoals(Number(event.target.value))} />
            </label>
            <label>
              Away
              <input type="number" min="0" value={liveAwayGoals} onChange={(event) => setLiveAwayGoals(Number(event.target.value))} />
            </label>
          </div>
          <button className="secondary-button" onClick={() => loadPrediction(true)} disabled={loading}>
            <Activity size={16} />
            Update live
          </button>
        </aside>

        <section className="main-grid">
          <article className="prediction-panel">
            <div className="section-heading">
              <BarChart3 size={20} />
              <h2>{prediction ? `${prediction.home_team} vs ${prediction.away_team}` : "Prediction"}</h2>
            </div>
            {prediction && (
              <>
                <div className="headline-row">
                  <div>
                    <p className="eyebrow">Most likely scoreline</p>
                    <strong>{prediction.predicted_scoreline}</strong>
                  </div>
                  <div className={prediction.insufficient_data ? "warning-chip" : "ok-chip"}>
                    {prediction.insufficient_data ? <CircleAlert size={15} /> : <Gauge size={15} />}
                    <span>{prediction.insufficient_data ? "Insufficient advanced data" : "Data complete"}</span>
                  </div>
                </div>
                <div className="chart-wrap">
                  <ResponsiveContainer width="100%" height={230}>
                    <BarChart data={probabilityRows}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} />
                      <XAxis dataKey="name" />
                      <YAxis domain={[0, 100]} tickFormatter={(value) => `${value}%`} />
                      <Tooltip formatter={(value) => `${value}%`} />
                      <Bar dataKey="value" fill="#0f766e" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="summary">{prediction.analyst_summary}</p>
                <ul className="driver-list">
                  {prediction.drivers.map((driver) => <li key={driver}>{driver}</li>)}
                </ul>
              </>
            )}
          </article>

          <article className="analysis-panel">
            <div className="section-heading">
              <Shield size={20} />
              <h2>Tactical Edge</h2>
            </div>
            {prediction && (
              <div className="stack">
                {prediction.tactical_report.zone_edges.map((edge) => <p key={edge}>{edge}</p>)}
                {prediction.tactical_report.key_battles.map((battle) => <p key={battle}>{battle}</p>)}
                <p>{prediction.tactical_report.set_piece_threat}</p>
              </div>
            )}
          </article>

          <article className="fixtures-panel">
            <div className="section-heading">
              <CalendarDays size={20} />
              <h2>Upcoming Fixtures</h2>
            </div>
            <div className="fixture-list">
              {fixtures.map((fixture) => (
                <div className="fixture-row" key={fixture.id}>
                  <div>
                    <strong>{fixture.home_team} vs {fixture.away_team}</strong>
                    <span>{new Date(fixture.kickoff).toLocaleString()}</span>
                  </div>
                  <b>{Math.round(fixture.prediction.probabilities.home_win * 100)}%</b>
                </div>
              ))}
            </div>
          </article>

          <article className="player-panel">
            <div className="section-heading">
              <UserRound size={20} />
              <h2>Player Card</h2>
            </div>
            {player && (
              <div>
                <div className="player-head">
                  <div>
                    <strong>{player.name}</strong>
                    <span>{player.position} · {player.discrepancy_label}</span>
                  </div>
                  <b>{player.impact_score}</b>
                </div>
                <div className="metric-grid">
                  <Metric label="Real rating" value={player.real_world_form.rating_per_match} />
                  <Metric label="Goals" value={player.real_world_form.goals} />
                  <Metric label="FIFA overall" value={player.fifa_attributes.overall} />
                  <Metric label="Pace" value={player.fifa_attributes.pace} />
                </div>
              </div>
            )}
          </article>

          <article className="standings-panel">
            <div className="section-heading">
              <Trophy size={20} />
              <h2>Projected Table</h2>
            </div>
            <table>
              <thead>
                <tr><th>#</th><th>Team</th><th>Pts</th><th>Proj</th></tr>
              </thead>
              <tbody>
                {standings.map((row) => (
                  <tr key={row.team_id}>
                    <td>{row.rank}</td>
                    <td>{row.team}</td>
                    <td>{row.points}</td>
                    <td>{row.projected_points}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </article>
        </section>
      </section>
    </main>
  );
}

function Metric({ label, value }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

async function fetchJson(path, options) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    throw new Error(`API request failed: ${response.status}`);
  }
  return response.json();
}

createRoot(document.getElementById("root")).render(<App />);

