import { useEffect, useState } from "react";
import { ProvenanceTree } from "./components/ProvenanceTree";
import { ShockDiffView } from "./components/ShockDiffView";
import { CompanyReportItem, ResearchDeskReport } from "./types";

type ActiveTab = "portfolio" | "provenance" | "quarantine" | "shock";

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function tierClass(tier: string): string {
  if (tier === "TIER_1") return "tier-1";
  if (tier === "TIER_2") return "tier-2";
  return "tier-3";
}

export function App() {
  const [report, setReport] = useState<ResearchDeskReport | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>("portfolio");
  const [selectedCompanyCode, setSelectedCompanyCode] = useState<string>("");
  const [languageCode, setLanguageCode] = useState<string>("en");
  const [companyDetail, setCompanyDetail] = useState<CompanyReportItem | null>(
    null
  );
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [dataMode, setDataMode] = useState<string>("anonymised");
  const [customTickers, setCustomTickers] = useState<string>(
    "RELIANCE.NS,TCS.NS,HDFCBANK.NS,ICICIBANK.NS,INFY.NS,SBIN.NS,ITC.NS,LT.NS"
  );
  const [runError, setRunError] = useState<string>("");

  async function fetchReport() {
    const response = await fetch("/api/report");
    const payload: ResearchDeskReport = await response.json();
    setReport(payload);
    if (payload.dataset_info.data_mode) {
      setDataMode(payload.dataset_info.data_mode);
    }
    if (payload.companies.length > 0) {
      const targetCode = selectedCompanyCode || payload.companies[0].company_code;
      setSelectedCompanyCode(targetCode);
    }
  }

  async function fetchCompanyDetail(code: string, lang: string) {
    if (!code) return;
    const response = await fetch(
      `/api/stocks/${encodeURIComponent(code)}?lang=${encodeURIComponent(lang)}`
    );
    if (response.ok) {
      const detail: CompanyReportItem = await response.json();
      setCompanyDetail(detail);
    }
  }

  useEffect(() => {
    fetchReport();
  }, []);

  useEffect(() => {
    if (selectedCompanyCode) {
      fetchCompanyDetail(selectedCompanyCode, languageCode);
    }
  }, [selectedCompanyCode, languageCode]);

  async function handleRefreshRun(overrideMode?: string) {
    const targetMode = overrideMode || dataMode;
    setRefreshing(true);
    setRunError("");
    try {
      const params = new URLSearchParams({
        lang: languageCode,
        data_mode: targetMode,
      });
      if (targetMode === "live_nse" && customTickers.trim()) {
        params.set("tickers", customTickers.trim());
      }
      const response = await fetch(`/api/run?${params.toString()}`, {
        method: "POST",
      });
      if (!response.ok) {
        const errPayload = await response.json();
        throw new Error(errPayload.detail || "Research run failed");
      }
      const freshReport: ResearchDeskReport = await response.json();
      setReport(freshReport);
      setDataMode(freshReport.dataset_info.data_mode || targetMode);
      if (freshReport.companies.length > 0) {
        const nextCode = freshReport.companies[0].company_code;
        setSelectedCompanyCode(nextCode);
        await fetchCompanyDetail(nextCode, languageCode);
      }
    } catch (err) {
      setRunError(err instanceof Error ? err.message : "Failed to run pipeline");
    } finally {
      setRefreshing(false);
    }
  }

  function speakBrief() {
    if (!companyDetail || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(
      companyDetail.localized_brief.speech_script
    );
    utterance.lang = companyDetail.localized_brief.speech_locale || "en-IN";
    window.speechSynthesis.speak(utterance);
  }

  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }

  if (!report) {
    return (
      <div className="shell">
        <p className="subtitle">Loading Autonomous AI Research Desk...</p>
      </div>
    );
  }

  const investedPct = ((1.0 - report.portfolio.cash_weight) * 100).toFixed(1);
  const companyCodes = report.companies.map((item) => item.company_code);

  return (
    <>
      <div className="disclaimer-banner">{report.educational_disclaimer}</div>
      <div className="shell">
        <header className="header">
          <div>
            <h1>Autonomous AI Research Desk</h1>
            <div className="subtitle">
              Mode: {(report.dataset_info.data_mode || "anonymised").toUpperCase()} • Cutoff T:{" "}
              {report.dataset_info.cutoff_date} • Companies:{" "}
              {report.dataset_info.company_count} • Approved Docs:{" "}
              {report.dataset_info.approved_docs}/
              {report.dataset_info.total_input_docs} • Post-Cutoff Filtered:{" "}
              {report.dataset_info.filtered_post_cutoff_rows} rows,{" "}
              {report.dataset_info.filtered_post_cutoff_docs} docs
              {report.dataset_info.is_synthetic_demo
                ? " (Synthetic Demo Slice)"
                : ""}
            </div>
            {report.dataset_info.live_source_status && (
              <div className="subtitle" style={{ color: "var(--accent-teal)" }}>
                Live Feeds: {String(report.dataset_info.live_source_status.price_source || "NSE")} •
                NSE Filings: {String(report.dataset_info.live_source_status.nse_corporate_filings ?? 0)} •
                News RSS: {String(report.dataset_info.live_source_status.google_news_rss_docs ?? 0)} •
                RBI RSS: {String(report.dataset_info.live_source_status.rbi_macro_rss || "n/a")} •
                Upstox LTP: {String(report.dataset_info.live_source_status.upstox_ltp || "disabled")}
              </div>
            )}
            {runError && (
              <div style={{ color: "var(--accent-red)", marginTop: 6, fontSize: "0.86rem" }}>
                {runError}
              </div>
            )}
          </div>
          <div className="controls">
            <select
              value={dataMode}
              onChange={(event) => setDataMode(event.target.value)}
              aria-label="Data source mode"
            >
              <option value="anonymised">Anonymised Dataset (Frozen Cutoff T)</option>
              <option value="live_nse">Live Indian Market (NSE .NS)</option>
            </select>
            {dataMode === "live_nse" && (
              <input
                type="text"
                value={customTickers}
                onChange={(event) => setCustomTickers(event.target.value)}
                placeholder="RELIANCE.NS,TCS.NS,..."
                style={{ minWidth: 260 }}
              />
            )}
            <button
              type="button"
              className="primary"
              disabled={refreshing}
              onClick={() => handleRefreshRun()}
            >
              {refreshing
                ? "Running Pipeline..."
                : dataMode === "live_nse"
                ? "Fetch Live NSE & Run"
                : "Refresh Research Run"}
            </button>
          </div>
        </header>

        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Paper Portfolio Invested / Cash</div>
            <div className="kpi-value">
              {investedPct}% / {(report.portfolio.cash_weight * 100).toFixed(1)}%
            </div>
            <div className="kpi-sub">
              Est. Sharpe: {report.portfolio.expected_sharpe_ratio.toFixed(2)}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Worst Historical Drawdown</div>
            <div className="kpi-value">
              {pct(report.portfolio.worst_historical_drawdown)}
            </div>
            <div className="kpi-sub">
              Stress Scale Factor: {report.portfolio.stress_scale_factor.toFixed(2)}x
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Quant Calibration (OOF Brier)</div>
            <div className="kpi-value">
              {report.quant_diagnostics.oof_brier_calibrated.toFixed(4)}
            </div>
            <div className="kpi-sub">
              {report.quant_diagnostics.selected_model} (
              {report.quant_diagnostics.calibration_method})
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Citation Faithfulness</div>
            <div className="kpi-value">
              {(report.citation_faithfulness.faithfulness_rate * 100).toFixed(1)}%
            </div>
            <div className="kpi-sub">
              {report.citation_faithfulness.verified_claims} /{" "}
              {report.citation_faithfulness.total_claims} claims verified
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">"BS Detector" Blocked Threats</div>
            <div className="kpi-value">
              {report.security_summary.total_quarantined} threats
            </div>
            <div className="kpi-sub">
              {report.security_summary.prompt_injections_blocked} injections,{" "}
              {report.security_summary.rumours_and_hype_blocked} rumours/hype
            </div>
          </div>
        </section>

        <nav className="tabs">
          <button
            type="button"
            className={`tab-btn ${activeTab === "portfolio" ? "active" : ""}`}
            onClick={() => setActiveTab("portfolio")}
          >
            1. Paper Portfolio Dashboard
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "provenance" ? "active" : ""}`}
            onClick={() => setActiveTab("provenance")}
          >
            2. Debate, Provenance Tree &amp; Voice Brief
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "quarantine" ? "active" : ""}`}
            onClick={() => setActiveTab("quarantine")}
          >
            3. "BS Detector" Quarantine Log
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "shock" ? "active" : ""}`}
            onClick={() => setActiveTab("shock")}
          >
            4. Live Market Shock Diff
          </button>
        </nav>

        {activeTab === "portfolio" && (
          <div>
            <div className="card">
              <h3 style={{ marginTop: 0 }}>Sector Exposure vs. 25% Safety Cap</h3>
              {Object.entries(report.portfolio.sector_weights).map(
                ([sectorName, weight]) => {
                  const widthPct = Math.min(100, (weight / 0.25) * 100);
                  return (
                    <div key={sectorName} className="sector-row">
                      <div className="sector-meta">
                        <span>{sectorName}</span>
                        <span className="mono">
                          {(weight * 100).toFixed(2)}% / 25.0% max
                        </span>
                      </div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{ width: `${widthPct.toFixed(1)}%` }}
                        />
                      </div>
                    </div>
                  );
                }
              )}
            </div>

            <div className="card">
              <h3 style={{ marginTop: 0 }}>
                Calibrated Forecasts &amp; Fractional Kelly Paper Weights
              </h3>
              <table>
                <thead>
                  <tr>
                    <th>Company Code</th>
                    <th>Sector</th>
                    <th>P_quant</th>
                    <th>Conviction (s)</th>
                    <th>P_final (Log-Odds)</th>
                    <th>Paper Weight</th>
                    <th>Citations</th>
                  </tr>
                </thead>
                <tbody>
                  {report.companies.map((item) => {
                    const prob = item.probability_update;
                    const metrics = item.debate.verification_metrics;
                    return (
                      <tr
                        key={item.company_code}
                        className="clickable"
                        onClick={() => {
                          setSelectedCompanyCode(item.company_code);
                          setActiveTab("provenance");
                        }}
                      >
                        <td>
                          <strong>{item.company_code}</strong>
                        </td>
                        <td>{item.sector}</td>
                        <td className="mono">{pct(prob.quant_probability)}</td>
                        <td className="mono">
                          {prob.conviction_score > 0 ? "+" : ""}
                          {prob.conviction_score}
                        </td>
                        <td className="mono">
                          <strong>{pct(prob.final_probability)}</strong>
                        </td>
                        <td className="mono">
                          {(item.portfolio_weight * 100).toFixed(2)}%
                        </td>
                        <td className="mono">
                          {metrics.verified_claims}/{metrics.total_claims}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {activeTab === "provenance" && (
          <div>
            <div className="card">
              <div className="controls">
                <label htmlFor="companySelect">Company:</label>
                <select
                  id="companySelect"
                  value={selectedCompanyCode}
                  onChange={(event) => setSelectedCompanyCode(event.target.value)}
                >
                  {report.companies.map((item) => (
                    <option key={item.company_code} value={item.company_code}>
                      {item.company_code} ({item.sector})
                    </option>
                  ))}
                </select>
                <label htmlFor="langSelect">Vernacular Briefing:</label>
                <select
                  id="langSelect"
                  value={languageCode}
                  onChange={(event) => setLanguageCode(event.target.value)}
                >
                  <option value="en">English</option>
                  <option value="hi">Hindi (हिन्दी)</option>
                  <option value="ml">Malayalam (മലയാളം)</option>
                  <option value="ta">Tamil (தமிழ்)</option>
                  <option value="mr">Marathi (मराठी)</option>
                  <option value="te">Telugu (తెలుగు)</option>
                </select>
                <button type="button" onClick={speakBrief}>
                  Listen (Voice Note)
                </button>
                <button type="button" onClick={stopSpeaking}>
                  Stop Audio
                </button>
              </div>
            </div>

            {companyDetail && (
              <>
                <div className="plain-box">
                  <h3 style={{ marginTop: 0 }}>
                    {companyDetail.retail_brief.headline}
                  </h3>
                  <p>
                    <strong>
                      {companyDetail.localized_brief.language_label} Plain
                      Summary:
                    </strong>{" "}
                    {companyDetail.localized_brief.translated_summary}
                  </p>
                  <p>
                    <strong>What the Numbers Say:</strong>{" "}
                    {companyDetail.retail_brief.what_numbers_say}
                  </p>
                  <p>
                    <strong>What Verified Documents Say:</strong>{" "}
                    {companyDetail.retail_brief.what_documents_say}
                  </p>
                  <p>
                    <strong>Paper Allocation Logic:</strong>{" "}
                    {companyDetail.retail_brief.portfolio_action_reason}
                  </p>
                  <div className="subtitle">
                    Key Risks:{" "}
                    {companyDetail.retail_brief.risk_warnings.join(" • ")}
                  </div>
                </div>

                <ProvenanceTree
                  key={companyDetail.company_code}
                  debate={companyDetail.debate}
                  sourceDocuments={report.source_documents}
                />
              </>
            )}
          </div>
        )}

        {activeTab === "quarantine" && (
          <div className="card">
            <h3 style={{ marginTop: 0 }}>
              "BS Detector" Quarantine Log — Blocked Rumours, Hype &amp; Injections
            </h3>
            <table>
              <thead>
                <tr>
                  <th>Doc ID</th>
                  <th>Company</th>
                  <th>Tier</th>
                  <th>Reason</th>
                  <th>Matched Rule</th>
                  <th>Blocked Snippet</th>
                </tr>
              </thead>
              <tbody>
                {report.security_summary.quarantine_entries.length === 0 ? (
                  <tr>
                    <td colSpan={6}>No threats quarantined in this dataset slice.</td>
                  </tr>
                ) : (
                  report.security_summary.quarantine_entries.map((entry, idx) => (
                    <tr key={`${entry.doc_id}-${idx}`}>
                      <td className="mono">{entry.doc_id}</td>
                      <td>{entry.company_code}</td>
                      <td>
                        <span className={`badge ${tierClass(entry.trust_tier)}`}>
                          {entry.trust_tier}
                        </span>
                      </td>
                      <td>
                        <span className="badge blocked-badge">{entry.reason}</span>
                      </td>
                      <td className="mono">{entry.matched_rule}</td>
                      <td>{entry.snippet}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        )}

        {activeTab === "shock" && <ShockDiffView companyCodes={companyCodes} />}
      </div>
    </>
  );
}
