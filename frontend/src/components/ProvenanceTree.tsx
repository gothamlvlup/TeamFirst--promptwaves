import { useState } from "react";
import {
  ClaimRecord,
  CompanyDebateResult,
  SourceDocumentRecord,
} from "../types";

interface ProvenanceTreeProps {
  debate: CompanyDebateResult;
  sourceDocuments: Record<string, SourceDocumentRecord>;
}

interface BranchItem {
  id: string;
  title: string;
  stanceLabel: string;
  summary: string;
  claims: ClaimRecord[];
  warnings: string[];
}

function tierBadgeClass(tier: string): string {
  if (tier === "TIER_1") return "tier-1";
  if (tier === "TIER_2") return "tier-2";
  return "tier-3";
}

function HighlightedDocumentText({
  text,
  quote,
}: {
  text: string;
  quote: string;
}) {
  if (!quote) {
    return <span>{text}</span>;
  }
  const lowerText = text.toLowerCase();
  const lowerQuote = quote.trim().toLowerCase();
  const exactIndex = lowerText.indexOf(lowerQuote);
  if (exactIndex === -1) {
    return <span>{text}</span>;
  }
  const before = text.slice(0, exactIndex);
  const matched = text.slice(exactIndex, exactIndex + quote.trim().length);
  const after = text.slice(exactIndex + quote.trim().length);
  return (
    <span>
      {before}
      <mark className="quote-highlight">{matched}</mark>
      {after}
    </span>
  );
}

export function ProvenanceTree({
  debate,
  sourceDocuments,
}: ProvenanceTreeProps) {
  const branches: BranchItem[] = [
    {
      id: "judge",
      title: "Judge Verdict",
      stanceLabel: `CONVICTION ${debate.judge_verdict.conviction_score >= 0 ? "+" : ""}${debate.judge_verdict.conviction_score}`,
      summary: debate.judge_verdict.directional_thesis,
      claims: debate.judge_verdict.claims,
      warnings: debate.judge_verdict.key_risks,
    },
    {
      id: "bull",
      title: "Fundamental Bull Agent (TIER_1 & TIER_2 Only)",
      stanceLabel: debate.bull_brief.stance.toUpperCase(),
      summary: debate.bull_brief.summary,
      claims: debate.bull_brief.claims,
      warnings: [],
    },
    {
      id: "forensic",
      title: "Forensic / Skeptic Agent",
      stanceLabel: debate.forensic_brief.stance.toUpperCase(),
      summary: debate.forensic_brief.summary,
      claims: debate.forensic_brief.claims,
      warnings: debate.forensic_brief.rumour_warnings,
    },
    {
      id: "macro",
      title: "Macro & Risk Agent",
      stanceLabel: debate.macro_brief.stance.toUpperCase(),
      summary: debate.macro_brief.summary,
      claims: debate.macro_brief.claims,
      warnings: [],
    },
  ];

  const firstClaim =
    branches.flatMap((branch) => branch.claims)[0] ?? null;

  const [expanded, setExpanded] = useState<Record<string, boolean>>({
    judge: true,
    bull: true,
    forensic: true,
    macro: true,
  });
  const [selectedClaim, setSelectedClaim] = useState<ClaimRecord | null>(
    firstClaim
  );

  const activeClaim = selectedClaim ?? firstClaim;
  const activeSourceDoc = activeClaim
    ? sourceDocuments[activeClaim.doc_id]
    : undefined;

  return (
    <div className="provenance-layout">
      <div>
        {branches.map((branch) => {
          const isOpen = Boolean(expanded[branch.id]);
          return (
            <div key={branch.id} className="tree-branch">
              <button
                type="button"
                className="tree-header"
                onClick={() =>
                  setExpanded((prev) => ({ ...prev, [branch.id]: !isOpen }))
                }
              >
                <span>
                  {isOpen ? "▼" : "▶"} {branch.title}
                </span>
                <span className="badge tier-2">{branch.stanceLabel}</span>
              </button>
              {isOpen && (
                <div className="tree-body">
                  <div>{branch.summary}</div>
                  {branch.warnings.length > 0 && (
                    <div
                      className="subtitle"
                      style={{ color: "var(--accent-red)", marginTop: 8 }}
                    >
                      Watchpoints: {branch.warnings.join(" | ")}
                    </div>
                  )}
                  {branch.claims.length === 0 ? (
                    <div className="subtitle" style={{ marginTop: 8 }}>
                      No verified claims attached to this node.
                    </div>
                  ) : (
                    branch.claims.map((claim, idx) => {
                      const isSelected =
                        activeClaim?.doc_id === claim.doc_id &&
                        activeClaim?.verbatim_quote === claim.verbatim_quote &&
                        activeClaim?.claim === claim.claim;
                      return (
                        <button
                          key={`${branch.id}-${idx}`}
                          type="button"
                          className={`claim-btn ${isSelected ? "selected" : ""}`}
                          onClick={() => setSelectedClaim(claim)}
                        >
                          <div className="controls" style={{ marginBottom: 4 }}>
                            <span
                              className={`badge ${tierBadgeClass(claim.trust_tier)}`}
                            >
                              {claim.trust_tier}
                            </span>
                            <span className="mono">{claim.doc_id}</span>
                          </div>
                          <div>{claim.claim}</div>
                          <div className="subtitle">
                            Click to inspect &amp; highlight verbatim quote
                          </div>
                        </button>
                      );
                    })
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="source-doc-pane">
        <h3 style={{ marginTop: 0 }}>Source Provenance Inspector</h3>
        {!activeClaim ? (
          <p className="subtitle">
            Select any verified claim in the Debate &amp; Provenance Tree to highlight its exact verbatim quote.
          </p>
        ) : !activeSourceDoc ? (
          <p className="subtitle">
            Source document {activeClaim.doc_id} is unavailable in the approved corpus.
          </p>
        ) : (
          <div>
            <div className="controls" style={{ marginBottom: 10 }}>
              <span className={`badge ${tierBadgeClass(activeSourceDoc.trust_tier)}`}>
                {activeSourceDoc.trust_tier}
              </span>
              <span className="mono">{activeSourceDoc.doc_id}</span>
              <span className="subtitle">{activeSourceDoc.date}</span>
            </div>
            <h4 style={{ margin: "6px 0" }}>{activeSourceDoc.title}</h4>
            <p
              style={{
                background: "#0d1522",
                border: "1px solid var(--border-subtle)",
                borderRadius: 8,
                padding: 12,
                fontSize: "0.9rem",
              }}
            >
              <HighlightedDocumentText
                text={activeSourceDoc.text}
                quote={activeClaim.verbatim_quote}
              />
            </p>
            <div className="subtitle">
              Verified Claim: <strong>{activeClaim.claim}</strong>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
