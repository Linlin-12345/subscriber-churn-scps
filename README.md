# Subscriber Churn Prediction System (SCPS) — from plan to working model

I designed an AI churn-prediction system for **Netflix** in a TCD *Big Data & AI in Business* project: an **XGBoost + Cox proportional-hazards ensemble** with SHAP explainability and tiered retention interventions. That deliverable was a *strategy plan* — no code. **This repo implements the same methodology end-to-end** on a real public churn dataset (IBM Telco, 7,032 subscribers), so the design is demonstrably real, not theoretical.

`who churns` (XGBoost) · `when` (Cox survival) · `why` (SHAP) · `what to do` (risk tiers → interventions)

---

## Headline — the tiered design works

Probabilities are bucketed into Low (<30%) / Medium (30–70%) / High (>70%), each routed to a different intervention. On held-out data the tiers cleanly separate **actual** churn, so retention spend lands where churn concentrates — the plan's central claim, now evidenced.

![Risk tiers](figures/scps_risk_tiers.png)

| Tier | Customers | Actual churn rate | Plan's intervention |
|------|-----------|-------------------|---------------------|
| Low (<30%) | 815 | **6.9%** | Personalised content refresh (no incentive) |
| Medium (30–70%) | 519 | **30.1%** | Automated push + email |
| High (>70%) | 424 | **60.1%** | Human-led retention, override-logged |

## Model performance — honest read against the plan's targets

![Performance](figures/scps_xgb_performance.png)

| Metric | Result | Plan target | |
|--------|--------|-------------|--|
| AUC-ROC | 0.83 | ≥ 0.85 | just under |
| Recall (high-risk) | 0.78 | ≥ 0.70 | met |
| Precision | 0.53 | ≥ 0.75 | trade-off |
| Cox C-index | 0.83 | — | strong time-to-event ranking |

Class-weighting to catch churners (recall) costs precision at a 0.5 threshold — in production the threshold is a **business** lever (cost of a wasted offer vs a lost subscriber). Netflix's behavioural telemetry (session velocity, genre fatigue), absent from a static Telco snapshot, is where the plan expects the lift toward 0.90+. The transferable asset here is the **methodology**, not the exact number.

## Explainability

Every score ships with its drivers (SHAP) — the plan made this non-negotiable. Contract type, spend velocity and monthly charge dominate.

![SHAP drivers](figures/scps_shap_drivers.png)

---

## What this demonstrates

- Building a **survival + classification ensemble** (XGBoost for probability, Cox PH for time-to-event), not just a single classifier.
- **Explainable AI** with SHAP for stakeholder-facing decisions.
- Translating a model into an **operational decision system** (risk tiers → differentiated actions), and validating it against real outcomes.
- **Honest evaluation** — reporting results against pre-stated targets, including where they fall short and why, rather than curve-fitting.

## Repository structure

```
subscriber-churn-scps/
├── notebooks/
│   └── churn_prediction_scps.ipynb   # full, executed pipeline (renders on GitHub)
├── data/
│   └── telco_churn.csv               # IBM Telco Customer Churn (public)
├── figures/                          # exported charts
├── report/
│   └── SCPS_project_plan.pdf          # the strategy plan this implements
├── requirements.txt
└── README.md
```

## Reproduce

```bash
pip install -r requirements.txt
jupyter notebook notebooks/churn_prediction_scps.ipynb   # Run All
```

## Data
IBM **Telco Customer Churn** — a widely used public benchmark (7,043 rows; `tenure`, `Contract`, `MonthlyCharges`, `Churn`, etc.). Used here purely as a methodological proof; the original SCPS plan was designed for Netflix's own behavioural data.
