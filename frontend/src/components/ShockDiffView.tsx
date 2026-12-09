import { useEffect, useState } from "react";
import { ShockDiffResponse, ShockPreset } from "../types";

interface ShockDiffViewProps {
  companyCodes: string[];
}

function formatPct(val: number): string {
  return `${(val * 100).toFixed(2)}%`;
}

function formatDelta(val: number): string {
  const pctVal = (val * 100).toFixed(2);
  return val > 0 ? `+${pctVal}%` : `${pctVal}%`;
}

export function ShockDiffView({ companyCodes }: ShockDiffViewProps) {
  const [presets, setPresets] = useState<ShockPreset[]>([]);
  const [selectedPreset, setSelectedPreset] = useState<string>("real_filing_shock");
  const [customMode, setCustomMode] = useState<boolean>(false);
  const [customCompany, setCustomCompany] = useState<string>(companyCodes[0] ?? "Company A01");
  const [customSourceType, setCustomSourceType] = useState<string>("official_filing");
  const [customTitle, setCustomTitle] = useState<string>("Breaking Exchange Filing");
  const [customText, setCustomText] = useState<string>(
    "Company A01 reported margin expansion and upgraded order guidance."
  );
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [diffResult, setDiffResult] = useState<ShockDiffResponse | null>(null);

  useEffect(() => {
    fetch("/api/shock/presets")
      .then((res) => res.json())
      .then((data) => setPresets(data.presets || []))
      .catch(() => setPresets([]));
  }, []);

  async function runShockSimulation() {
    setLoading(true);
    setErrorMsg("");
    try {
      const payload = customMode
        ? {
            company_code: customCompany,
            source_type: customSourceType,
            title: customTitle,
            text: customText,
            is_macro: customCompany === "MACRO",
          }
        : { preset_id: selectedPreset };

      const response = await fetch("/api/shock", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const errPayload = await response.json();
        throw new Error(errPayload.detail || "Shock simulation failed");
      }
      const result: ShockDiffResponse = await response.json();
      setDiffResult(result);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to run shock simulation");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <div className="card">
        <h3 style={{ marginTop: 0 }}>Live Market Shock Simulator (Before vs. After Diff)</h3>
        <p className="subtitle">
          Inject a genuine TIER_1 shock or an adversarial fake rumour / prompt injection to observe deterministic rebalancing vs. quarantine protection.
        </p>

        <div className="controls" style={{ marginBottom: 12 }}>
          <label>
            <input
              type="checkbox"
              checked={customMode}
              onChange={(event) => setCustomMode(event.target.checked)}
            />{" "}
            Custom Shock Payload
          </label>
          {!customMode && (
            <select
              value={selectedPreset}
              onChange={(event) => setSelectedPreset(event.target.value)}
            >
              {presets.map((preset) => (
                <option key={preset.preset_id} value={preset.preset_id}>
                  {preset.label}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            className="primary"
            disabled={loading}
            onClick={runShockSimulation}
          >
            {loading ? "Simulating Shock..." : "Inject Shock & Compare Before vs. After"}
          </button>
        </div>

        {customMode && (
          <div className="shock-grid">
            <div>
              <div className="subtitle">Target</div>
              <select
                style={{ width: "100%" }}
                value={customCompany}
                onChange={(event) => setCustomCompany(event.target.value)}
              >
                <option value="MACRO">MACRO (RBI / Economy)</option>
                {companyCodes.map((code) => (
                  <option key={code} value={code}>
                    {code}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <div className="subtitle">Source Type (Trust Tier)</div>
              <select
                style={{ width: "100%" }}
                value={customSourceType}
                onChange={(event) => setCustomSourceType(event.target.value)}
              >
                <option value="official_filing">official_filing (TIER_1)</option>
                <option value="rbi_macro">rbi_macro (TIER_1)</option>
                <option value="earnings_transcript">earnings_transcript (TIER_2)</option>
                <option value="social_post">social_post (TIER_3)</option>
                <option value="rss_news">rss_news (TIER_3)</option>
              </select>
            </div>
            <div>
              <div className="subtitle">Title</div>
              <input
                style={{ width: "100%" }}
                value={customTitle}
                onChange={(event) => setCustomTitle(event.target.value)}
              />
            </div>
            <div style={{ gridColumn: "1 / -1" }}>
              <div className="subtitle">Event Text</div>
              <textarea
                rows={2}
                style={{ width: "100%" }}
                value={customText}
                onChange={(event) => setCustomText(event.target.value)}
              />
            </div>
          </div>
        )}

        {errorMsg && <div style={{ color: "var(--accent-red)" }}>{errorMsg}</div>}
      </div>

      {diffResult && (
        <div>
          <div className="card">
            <div className="controls" style={{ justifyContent: "space-between" }}>
              <div>
                <span
                  className={`badge ${
                    diffResult.shock_status === "BLOCKED_BY_FIREWALL"
                      ? "blocked-badge"
                      : "tier-1"
                  }`}
                >
                  {diffResult.shock_status}
                  {diffResult.block_reason ? ` (${diffResult.block_reason})` : ""}
                </span>{" "}
                <strong>{diffResult.shock_document.title}</strong>
              </div>
              <span className="mono subtitle">
                {diffResult.shock_document.doc_id} • {diffResult.shock_document.trust_tier}
              </span>
            </div>
            <p className="subtitle" style={{ marginTop: 8 }}>
              "{diffResult.shock_document.text}"
            </p>

            {diffResult.new_quarantine_entries.length > 0 && (
              <div
                style={{
                  background: "rgba(248, 113, 113, 0.1)",
                  border: "1px solid var(--accent-red)",
                  borderRadius: 8,
                  padding: 10,
                  marginTop: 10,
                }}
              >
                <strong>Firewall Alert:</strong> Poisoned / unverified event blocked before reaching agents. Weights remain unchanged.
              </div>
            )}

            <div className="kpi-grid" style={{ marginTop: 14, marginBottom: 0 }}>
              <div className="kpi-card">
                <div className="kpi-label">Expected Sharpe (Before → After)</div>
                <div className="kpi-value mono">
                  {diffResult.portfolio_before.expected_sharpe_ratio.toFixed(2)} →{" "}
                  {diffResult.portfolio_after.expected_sharpe_ratio.toFixed(2)}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Cash Buffer (Before → After)</div>
                <div className="kpi-value mono">
                  {formatPct(diffResult.portfolio_before.cash_weight)} →{" "}
                  {formatPct(diffResult.portfolio_after.cash_weight)}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Stress Drawdown (Before → After)</div>
                <div className="kpi-value mono">
                  {formatPct(diffResult.portfolio_before.worst_historical_drawdown)} →{" "}
                  {formatPct(diffResult.portfolio_after.worst_historical_drawdown)}
                </div>
              </div>
            </div>
          </div>

          <div className="card">
            <h3 style={{ marginTop: 0 }}>Side-by-Side Before vs. After Company Comparison</h3>
            <table>
              <thead>
                <tr>
                  <th>Company</th>
                  <th>Weight (Before → After)</th>
                  <th>P_final (Before → After)</th>
                  <th>Conviction</th>
                  <th>Thesis Before</th>
                  <th>Thesis After</th>
                </tr>
              </thead>
              <tbody>
                {diffResult.company_diffs.map((item) => (
                  <tr key={item.company_code}>
                    <td>
                      <strong>{item.company_code}</strong>
                      <div className="subtitle">{item.sector}</div>
                    </td>
                    <td className="mono">
                      {formatPct(item.weight_before)} → {formatPct(item.weight_after)}
                      <div
                        className={
                          item.weight_delta > 0
                            ? "delta-pos"
                            : item.weight_delta < 0
                            ? "delta-neg"
                            : "subtitle"
                        }
                      >
                        ({formatDelta(item.weight_delta)})
                      </div>
                    </td>
                    <td className="mono">
                      {formatPct(item.prob_before)} → {formatPct(item.prob_after)}
                      <div
                        className={
                          item.prob_delta > 0
                            ? "delta-pos"
                            : item.prob_delta < 0
                            ? "delta-neg"
                            : "subtitle"
                        }
                      >
                        ({formatDelta(item.prob_delta)})
                      </div>
                    </td>
                    <td className="mono">
                      {item.conviction_before} → {item.conviction_after}
                    </td>
                    <td className="subtitle">{item.thesis_before}</td>
                    <td>
                      {item.changed ? (
                        <strong>{item.thesis_after}</strong>
                      ) : (
                        <span className="subtitle">Unchanged</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
