# Banas Dairy (Banas-III Butter Plant) — Moisture Prediction & Golden Batch Pipeline

End-to-end machine learning pipeline, calibrated real-time moisture predictor, two-sided operator control advisor, and Golden Batch optimization system built from **4 months of real plant records** (`2026-08-01` to `2026-11-21`: 122 calendar days, 2,652 clean hourly CBMM runs, 201 scored production batches) for **Banas Dairy — Butter Plant 3 (Palanpur, Gujarat)**.

---

## Complete Knowledge Base Index

Every engineering decision, domain rule, data transformation, model trade-off, and factory integration spec is documented in this repository so any engineer or AI agent has full context:

| Document | Purpose |
|---|---|
| **[`HANDOFF.md`](HANDOFF.md)** | Concise AI-agent & backend integration contract (30-minute inference payload, exact 15-feature vector, JSON model traversal, retraining & Champion-Challenger workflow). |
| **[`docs/walkthrough.md`](docs/walkthrough.md)** | **Detailed Chronological Walkthrough** — step-by-step narrative of everything done from the 43 raw messy plant files through data cleaning, iterations, bug fixes, and both final dashboards. |
| **[`docs/DECISION_LOG.md`](docs/DECISION_LOG.md)** | **Complete Decision & Reasoning Log** — every major data, ML, control, UX, and deployment decision we made, what alternatives were rejected, **why** each choice was made, and its exact consequences/trade-offs. |
| **[`docs/DATA_AND_DOMAIN_KNOWLEDGE.md`](docs/DATA_AND_DOMAIN_KNOWLEDGE.md)** | Dairy process physics (Banas-III Butter Section), acronym glossary, raw-to-processed dataset lineage, the 4 real data traps & quarantine rules, all 6 batch-wise target bell curves, Line 1 vs Line 2 audit, and `₹0.96 Cr/yr` ROI math. |
| **[`docs/MODELING_AND_CONTROL_ARCHITECTURE.md`](docs/MODELING_AND_CONTROL_ARCHITECTURE.md)** | Feature engineering (10 upstream `X` + 3 physics ratios), pure-NumPy 4-algorithm suite (`RF`, `GBT`, `Ridge`, `CART`), date-grouped CV vs 100%-data fit, deviation amplification ($\alpha$), Two-Sided Control Advisor (`computeControlPlan`), and Golden Batch scoring. |
| **[`docs/FACTORY_DEPLOYMENT_PLAN.md`](docs/FACTORY_DEPLOYMENT_PLAN.md)** | Factory-floor OT/IT integration architecture (Purdue Model L1–L4, read-only Dual-NIC edge IPC), tag-to-protocol mapping (`OPC UA` / `MIS SQL` / `Modbus TCP`), Docker stack, India hardware procurement BOM (INR), dairy washdown specs, Day-1 audit checklist, and 10-week rollout plan. |

---

## Quick Start

```bash
pip install -r requirements.txt

# Retrain all 4 moisture models on 100% of clean plant data (zero duplicate rows)
# and regenerate models/moisture_predictor_100pct_data.json
python3 src/build_moisture_predictor_100pct.py
```

---

## Repository Structure

```text
Banas Dairy Pipeline/
├── README.md                               # Project overview & knowledge base index
├── HANDOFF.md                              # Downstream AI-agent & backend integration spec
├── requirements.txt                        # Minimal pure-NumPy/Pandas dependencies
├── docs/
│   ├── DECISION_LOG.md                     # Every decision & specific "WHY" reasoning
│   ├── DATA_AND_DOMAIN_KNOWLEDGE.md        # Plant process, data traps, KPIs & ROI math
│   ├── MODELING_AND_CONTROL_ARCHITECTURE.md# ML models, amplification math & control advisor
│   └── FACTORY_DEPLOYMENT_PLAN.md          # Onsite Purdue L3.5 architecture & India BOM
├── models/
│   └── moisture_predictor_100pct_data.json # Serialized 4-model artifact + amp + Green Zones
├── src/
│   ├── ml_models.py                        # Pure-NumPy RF, GBT, Ridge & CART implementations
│   ├── build_moisture_predictor_100pct.py  # 100%-data trainer, amplification & JSON exporter
│   ├── run_golden_batch_analysis.py        # 0–100 batch scoring & Operator Green Zones
│   └── build_dashboard_data.py             # Golden Batch KPIs, 6 bell curves & correlations
├── data/
│   ├── cbmm_hourly_enriched.csv            # Audited hourly CBMM + SCADA + CRT master table
│   ├── golden_envelopes.csv                # 4-regime Operator Green Zones
│   ├── batch_scores.csv                    # 201 scored production batches (123 TB, 78 WB)
│   ├── daily_plant_master.csv              # 122-day plant summary
│   └── dashboard_data.json                 # Aggregated Golden Batch JSON bundle
└── dashboards/
    ├── moisture_predictor_100pct.html      # Offline-ready live predictor & 4-shift replay UI
    └── golden_batch_optimizer.html         # Offline-ready Golden Batch & 6-bell-curve UI
```

---

## Key Headline Results (Butter Plant 3, Palanpur)

- **Recoverable Annual Value:** **`₹0.96 Cr/yr`** (`18.4 tonnes/yr` butterfat @ `₹520/kg`) — `8.3 t/yr` from tightening moisture (`15.78% → 15.84%`) + `10.1 t/yr` from reducing buttermilk fat loss (`0.751% → 0.695%`).
- **Unified Moisture Target Band:** **`15.81% – 15.92%`** (aim `15.86%`; `15.92% – 16.00%` caution buffer; `16.00%` hard FSSAI legal ceiling).
- **Live Soft-Sensor Accuracy (Zero Live Lab Input):**
  - Strict unseen-day 5-fold CV MAE: **`±0.088%`** (near hourly lab measurement precision).
  - 100%-data amplified fit (Random Forest, $\alpha = 1.99\times$): **`±0.0581%` MAE** (`52.2%` $R^2$), tracking both dry dips (`15.60%`) and the real `5 Sep` legal breach (`16.50%`, shift MAE `±0.049%`).
- **Line 1 vs Line 2 Gap:** Line 1 averages **`70.1`** Golden Score (`4,934 kg/hr`, `12.98 °C` exit temp, `1.75 t/hr`) vs Line 2's **`62.7`** (`3,172 kg/hr`, `13.60 °C`, `1.23 t/hr`).
