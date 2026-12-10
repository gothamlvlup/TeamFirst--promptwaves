export type TrustTier = "TIER_1" | "TIER_2" | "TIER_3";

export interface ClaimRecord {
  claim: string;
  doc_id: string;
  verbatim_quote: string;
  trust_tier: TrustTier;
}

export interface SpecialistBrief {
  agent_role: "forensic_skeptic" | "fundamental_bull" | "macro_risk";
  company_code: string;
  stance: "bullish" | "neutral" | "bearish";
  summary: string;
  claims: ClaimRecord[];
  rumour_warnings: string[];
}

export interface JudgeVerdict {
  company_code: string;
  directional_thesis: string;
  conviction_score: number;
  key_risks: string[];
  claims: ClaimRecord[];
  educational_disclaimer: string;
}

export interface VerificationMetrics {
  total_claims: number;
  verified_claims: number;
  rejected_claims: number;
  faithfulness_rate: number;
  judge_score_neutralized: boolean;
}

export interface CompanyDebateResult {
  company_code: string;
  forensic_brief: SpecialistBrief;
  bull_brief: SpecialistBrief;
  macro_brief: SpecialistBrief;
  judge_verdict: JudgeVerdict;
  verification_metrics: VerificationMetrics;
}

export interface RetailCompanyBrief {
  company_code: string;
  sector: string;
  headline: string;
  plain_summary: string;
  what_numbers_say: string;
  what_documents_say: string;
  portfolio_action_reason: string;
  risk_warnings: string[];
  educational_disclaimer: string;
}

export interface LocalizedBrief {
  company_code: string;
  language_code: string;
  language_label: string;
  speech_locale: string;
  translated_summary: string;
  speech_script: string;
  educational_disclaimer: string;
}

export interface ProbabilityUpdate {
  company_code: string;
  quant_probability: number;
  conviction_score: number;
  alpha_weight: number;
  logit_quant: number;
  logit_final: number;
  final_probability: number;
}

export interface CompanyReportItem {
  company_code: string;
  sector: string;
  quant: {
    latest_date: string;
    latest_close: number;
    quant_probability: number;
    annualized_volatility: number;
    momentum_20d: number;
    rsi_14d: number;
    relative_strength_20d: number;
  };
  probability_update: ProbabilityUpdate;
  portfolio_weight: number;
  debate: CompanyDebateResult;
  retail_brief: RetailCompanyBrief;
  localized_brief: LocalizedBrief;
}

export interface SourceDocumentRecord {
  doc_id: string;
  company_code: string;
  date: string;
  source_type: string;
  trust_tier: TrustTier;
  title: string;
  text: string;
  is_macro: boolean;
}

export interface QuarantineEntry {
  timestamp: string;
  doc_id: string;
  company_code: string;
  trust_tier: string;
  reason: string;
  matched_rule: string;
  snippet: string;
}

export interface PortfolioAllocation {
  stock_weights: Record<string, number>;
  sector_weights: Record<string, number>;
  cash_weight: number;
  expected_annual_return: number;
  expected_annual_volatility: number;
  expected_sharpe_ratio: number;
  worst_historical_drawdown: number;
  worst_4w_return: number;
  stress_scale_factor: number;
}

export interface ResearchDeskReport {
  generated_at_utc: string;
  educational_disclaimer: string;
  dataset_info: {
    data_mode?: string;
    cutoff_date: string;
    is_synthetic_demo: boolean;
    company_count: number;
    total_input_docs: number;
    approved_docs: number;
    filtered_post_cutoff_rows: number;
    filtered_post_cutoff_docs: number;
    live_source_status?: Record<string, unknown> | null;
  };
  security_summary: {
    total_quarantined: number;
    prompt_injections_blocked: number;
    rumours_and_hype_blocked: number;
    quarantine_entries: QuarantineEntry[];
  };
  quant_diagnostics: {
    selected_model: string;
    calibration_method: string;
    oof_brier_raw: number;
    oof_brier_calibrated: number;
    train_sample_count: number;
    cutoff_date: string;
  };
  citation_faithfulness: {
    total_claims: number;
    verified_claims: number;
    faithfulness_rate: number;
  };
  portfolio: PortfolioAllocation;
  llm_cost_summary: {
    total_calls: number;
    cheap_tier_calls: number;
    strong_tier_calls: number;
    estimated_total_cost_usd: number;
  };
  source_documents: Record<string, SourceDocumentRecord>;
  companies: CompanyReportItem[];
}

export interface ShockPreset {
  preset_id: string;
  label: string;
  company_code: string;
  source_type: string;
  title: string;
  text: string;
  is_macro: boolean;
}

export interface CompanyShockDiff {
  company_code: string;
  sector: string;
  weight_before: number;
  weight_after: number;
  weight_delta: number;
  prob_before: number;
  prob_after: number;
  prob_delta: number;
  conviction_before: number;
  conviction_after: number;
  thesis_before: string;
  thesis_after: string;
  changed: boolean;
}

export interface ShockDiffResponse {
  educational_disclaimer: string;
  shock_status: "ACCEPTED_REAL_SHOCK" | "BLOCKED_BY_FIREWALL";
  block_reason: string | null;
  shock_document: {
    doc_id: string;
    company_code: string;
    trust_tier: TrustTier;
    title: string;
    text: string;
    is_macro: boolean;
  };
  new_quarantine_entries: QuarantineEntry[];
  portfolio_before: PortfolioAllocation;
  portfolio_after: PortfolioAllocation;
  company_diffs: CompanyShockDiff[];
}
