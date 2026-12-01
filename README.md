# Coimbatore Salon Chain: A/B Experimentation & Causal Inference Analysis
> **Domain:** Retail & Services Analytics | **Methods:** A/B Testing, Power Analysis, Difference-in-Differences (DiD), CUPED  
> **Author:** Prathmesh Jadhav  

---

## 📌 1. Business Problem & Data Challenges
A 22-outlet salon and spa chain in Coimbatore launched an operational deposit policy last quarter (Q3) and observed higher sales, but did not separate **true causal impact** from **festive seasonality**.

This project analyzes **300,000 appointment, service, stylist, and product sales records** while resolving three real-world data issues:
1. **Mislabeled No-Shows:** Reconstructed true no-shows marked as `'Cancelled'` using cancellation lead times and reason codes (100% accuracy).
2. **Disparate Service Names:** Harmonized 42 outlet-specific service names into 7 canonical categories.
3. **Anonymous Walk-ins:** Flagged ~20.6% walk-in visits lacking `client_id`s and isolated them from client-level randomization.

---

## 📊 2. Key Results & Statistical Findings (95% Confidence Intervals)

### A. Prospective A/B Test (10,000 Randomized Clients)
- **Randomization & SRM Check:** Control = 5,032 | Treatment = 4,968 ($\chi^2 = 0.4096, p = 0.5222$ — **No SRM**). All baseline covariates balanced ($p > 0.25$).
- **45-Day Client Retention:** Increased from `38.08%` to `45.51%` (**+7.43%**, 95% CI: `[+5.51%, +9.36%]`, $p = 4.48 \times 10^{-14}$).
- **Post-Experiment Spend / Client:** Increased from `Rs. 1,138.74` to `Rs. 1,300.94` (**+Rs. 162.19**, 95% CI: `[+Rs. 135.33, +Rs. 189.06]`, $p = 4.19 \times 10^{-32}$).
- **Guardrail (Rebooked No-Show Rate):** Dropped from `13.15%` to `7.47%` (**-5.68%**, 95% CI: `[-7.54%, -3.82%]`, $p = 2.50 \times 10^{-9}$).
- **CUPED Variance Reduction:** Using pre-experiment spend ($\theta = 0.6134$) reduced variance by **45.34%**, cutting required test duration from **3.9 weeks down to 2.1 weeks**.

### B. Retrospective Policy Impact (Difference-in-Differences on Q3)
- **Parallel-Trends Assumption Check:** Pre-period (Q1 vs Q2) placebo DiD = `-0.10%` ($p = 0.8376$ — **Validated**).
- **Booked No-Show Rate (DiD):** **-4.45%** (95% CI: `[-5.63%, -3.28%]`, $p = 1.01 \times 10^{-7}$).
- **Segmentation (Winners vs. Losers):**
  - **Tier 1 Premium & Tier 2 Mid:** Net completions rose by **+4.74%** and **+2.88%**.
  - **Tier 3 Value Outlets:** Net completions dropped by **-2.91%** due to upfront deposit friction.

---

## ✅ 3. Executive Recommendation: **GO (Tiered Rollout)**
1. **Scale** automated rebooking reminders + 15% bundle vouchers across **all 22 outlets**.
2. **Retain** mandatory booking deposits in **Tier 1 & Tier 2** outlets.
3. **Exempt Tier 3 Value** outlets from upfront deposits and replace with friction-free WhatsApp confirmations.

---

## 📁 4. Repository Deliverables
- `salon_causal_analysis.ipynb` — Complete executable analysis notebook (Power Analysis, SRM, Welch's t-test, Bootstrap, CUPED, DiD, Segmentation & Plots).
- `salon_causal_analysis.py` — Standalone reproducible Python script.
- `Coimbatore_Salon_Experiment_Design_Document.docx` — Full statistical experiment design & power analysis document.
- `One_Page_Executive_Decision_Memo.docx` — Executive 1-page Go/No-Go memo & causal validity threats.
