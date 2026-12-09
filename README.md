# Signal in the Noise — Autonomous AI Research Desk

> **An adversarial-hardened, citation-verified, and Brier-calibrated multi-agent research desk built for Indian retail investors.**

Retail investors are drowning in unverified tips, coordinated social hype, and overconfident AI summaries. This system replaces noisy guesswork with an institutional-grade research pipeline that separates **statistical base rates** from **verified qualitative reasoning**, quarantines prompt injections and fake rumours, and explains every decision in plain language[cite: 1, 2].

> **Disclaimer:** *This project is built strictly for educational and paper-trading simulation purposes. It does not constitute financial advice or guarantee future returns.*

---

## Core Architecture

The system is split into four decoupled layers so untrusted text never touches reasoning agents, and LLMs never perform portfolio arithmetic:

```text
[Raw Filings, Macro, News & Social Feeds]
                   │
                   ▼
┌─────────────────────────────────────┐
│  1. Security & Quarantine Firewall  │ ──► Blocks Prompt Injections & Unverified Rumours
└─────────────────────────────────────┘     (Logs to "BS Detector" Quarantine Log)
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
┌───────────────┐   ┌───────────────────────┐
│ 2. Quant Base │   │ 3. 4-Agent Debate Desk│
│ LightGBM +    │   │ Forensic | Bull |     │
│ Platt Scaling │   │ Macro    | Judge      │
└───────┬───────┘   └───────────┬───────────┘
        │                       │
        │           ┌───────────▼───────────┐
        │           │ Python Citation Gate  │ ──► Drops any claim without an exact
        │           │ (Substring + NLI)     │     verbatim quote in source docs
        │           └───────────┬───────────┘
        └───────────┬───────────┘
                    ▼
┌─────────────────────────────────────┐
│  4. Bounded Log-Odds & Risk Engine  │ ──► Fractional Kelly + Sector Caps +
└─────────────────────────────────────┘     Historical Drawdown Stress-Test
                    │
                    ▼
┌─────────────────────────────────────┐
│  5. Retail Investor Dashboard & TTS │ ──► Provenance Tree, Shock Diff &
└─────────────────────────────────────┘     Vernacular Voice Briefings