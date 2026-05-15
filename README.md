# Decoding Customer Value: A SQL-Driven Retention Strategy
### D2C Fashion Brand — Customer Intelligence & Feature Engineering

---
**Kaggle Notebook:** (https://www.kaggle.com/code/valarmorghulis30/decoding-the-customer-value)

## Project Overview

A direct-to-consumer (D2C) fashion brand has transactional and behavioural data covering ~3,900 customers but no intelligence built on top of it. This project answers a single critical strategic question:

> *"Is the business successfully building a loyal customer base, or is it reliant on continuous promotional activity? And what strategic actions should be taken under either scenario?"*

Using Python for feature engineering and machine learning, this notebook transforms raw shopping behaviour data into actionable customer intelligence — including a promo dependency score, value tiers, satisfaction flags, ML-driven churn risk scores, and a data-backed retention playbook.

---

## Problem Statement

Using only transactional and behavioural data, the brand needs to:

1. Identify genuinely loyal customers vs. those who only buy when there is a discount
2. Understand which behavioural patterns today predict high customer value over time
3. Find geographies and demographics that are commercially underlevered
4. Build a retention strategy that reduces discount dependency without hurting sales volume
5. Define the brand's ideal customer profile with enough specificity to act on it

---

## Dataset

| Field | Description |
|---|---|
| `Customer ID` | Unique customer identifier |
| `Age` | Customer age |
| `Gender` | Male / Female |
| `Item Purchased` | Product name |
| `Category` | Clothing / Accessories / Footwear / Outerwear |
| `Purchase Amount (USD)` | Transaction value |
| `Location` | US state |
| `Size` | S / M / L / XL |
| `Color` | Product colour |
| `Season` | Spring / Summer / Fall / Winter |
| `Review Rating` | 1–5 star rating (2 missing values) |
| `Subscription Status` | Yes / No |
| `Shipping Type` | Express / Standard / Free Shipping / etc. |
| `Discount Applied` | Yes / No |
| `Promo Code Used` | Yes / No |
| `Previous Purchases` | Count of prior transactions |
| `Payment Method` | Credit Card / PayPal / Venmo / etc. |
| `Frequency of Purchases` | Weekly / Monthly / Quarterly / etc. |

**Source:** [Kaggle — Shopping Behavior Updated Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/customer-shopping-trends-dataset)

> **Note:** The dataset has no loyalty score, no churn label, and no timestamps. Every metric is constructed from available variables, not assumed.

---

## Deliverables

| Deliverable | Description |
|---|---|
| `customer_intelligence_analysis.py` | Full Python script — cleaning, feature engineering, EDA, ML, retention strategy |
| `cleaned_engineered_dataset.csv` | Output dataset with all engineered features appended |
| `fig01` – `fig12` | 12 publication-ready visualisation figures |
| `requirements.txt` | Python dependency list |
| `README.md` | This file |

---

## Engineered Features

Every feature was designed to answer a specific business question. Metrics that do not lead to a decision were excluded.

### `promo_dep_score` — Promo Dependency Score (0–1)
**Logic:** Combines `discount_applied` + `promo_code_used` − 0.5 × `subscribed`, then min-max scaled to [0, 1].  
**Captures:** How much a customer relies on promotions to complete a purchase. Subscription status is a partial offset because subscribers signal brand commitment beyond price.  
**Answers:** *Who are the genuinely loyal customers vs. those who only buy when there is a discount?*

---

### `clv_proxy` — Customer Lifetime Value Proxy
**Logic:** `spend × freq_n × log(1 + prev_purchases)`  
**Captures:** Estimated lifetime revenue without timestamps. Purchase frequency sets the annualised rate; previous purchases act as a tenure weight.  
**Answers:** *What behavioural patterns today predict high customer value over time?*

---

### `value_tier` — Bronze / Silver / Gold / Platinum
**Logic:** Quartile-based cut on `clv_proxy`.  
**Captures:** Discrete customer value buckets for budget allocation, marketing CAC decisions, and tier-specific messaging.  
**Answers:** *What does the brand's ideal customer profile look like?*

---

### `satisfaction_flag` — Satisfied (1) / At-Risk (0)
**Logic:** `review_rating ≥ 4.0` → 1, else → 0. Threshold aligns with standard NPS "promoter" logic.  
**Captures:** A leading indicator of organic repurchase likelihood. Satisfied customers are more likely to return without a discount trigger.  
**Answers:** *What behavioural patterns today predict high customer value over time?*

---

### `purchase_intensity`
**Logic:** `(prev_purchases × freq_n) / 100`  
**Captures:** Rate of repeat buying — combines depth of relationship (purchases) with current engagement frequency.  
**Answers:** *Who are the genuinely loyal customers?*

---

### `geo_opportunity_flag`
**Logic:** States with above-median spend AND below-median promo dependency → flagged as 1.  
**Captures:** Organic demand geography — customers who spend heavily without needing discounts, indicating genuine brand pull.  
**Answers:** *Which geographies signal organic demand versus discount-driven volume?*

---

### `loyalty_A` & `loyalty_B` — Competing Loyalty Definitions
Two independent composite scores (0–100) to satisfy the brief's requirement to build and argue for competing definitions.

| Weight | Loyalty A (Behavioural) | Loyalty B (CLV-Centric) |
|---|---|---|
| 35% / 40% | Previous purchases | CLV proxy |
| 25% / 10% | Purchase intensity | Previous purchases |
| 20% / 20% | 1 − promo dependency | 1 − promo dependency |
| 10% / 20% | Satisfaction flag | Satisfaction flag |
| 10% / 10% | Subscribed | Subscribed |

**Validation:** Correlation between A and B ≥ 0.90, confirming internal consistency. Both definitions converge on the same customers — the brand should be confident using either.

---

## ML Models Used

| Model | Purpose |
|---|---|
| **K-Means Clustering** | Unsupervised customer segmentation (4–6 clusters, selected by silhouette score) |
| **PCA (2D)** | Segment visualisation and variance decomposition |
| **Random Forest** | Primary loyalty prediction + feature importance ranking |
| **Gradient Boosting** | Cross-validated loyalty prediction (strong baseline) |
| **Logistic Regression** | Interpretable benchmark for retention scoring |
| **Decision Tree** | Rule-based segment profiling |

All classifiers are evaluated by:
- 5-fold Stratified Cross-Validation AUC
- Test-set AUC, classification report, and confusion matrix

The best model's predicted probability becomes each customer's **retention score**. Churn risk = `1 − retention_score`.

---

## Retention Strategy

Churn risk is combined with value tier to assign one of seven concrete intervention actions per customer:

| Segment | Risk | Action | Trade-off |
|---|---|---|---|
| Platinum / Gold | High | VIP Winback — Priority Outreach | High cost; justified by CLV |
| Platinum / Gold | Medium | Loyalty Programme Upsell | Minimal cost; protects margin |
| Platinum / Gold | Low | Brand Ambassador Programme | Investment in advocacy |
| Silver | High | Discount Sunset + Personalised Offer | Short-term volume dip |
| Silver | Medium / Low | Category Expansion Campaign | Low risk; upsell opportunity |
| Bronze | High | Re-engagement Email Sequence | Low cost; low expectation |
| Bronze | Low / Medium | Standard Newsletter & Nurture | Baseline retention cost |

**Promotional Sunset Plan — key rule:**  
Start reducing discounts on Bargain Hunters only when `prev_purchases > 15`. Customers who have already bought 15+ times have demonstrated product–brand fit; removing the discount trigger tests true loyalty without abandoning new customers prematurely. Track: repurchase rate and avg spend without promo over a 90-day window.

---

## Visualisations Produced

| Figure | Title |
|---|---|
| `fig01` | Dataset Overview — Raw Distributions |
| `fig02` | Engineered Features — Distribution & Logic Validation |
| `fig03` | Value Tier Analysis — Who Is Worth What? |
| `fig04` | Promo Dependency vs. Loyalty — The Core Tension |
| `fig05` | Geographic Intelligence — Where Is Organic Demand Hiding? |
| `fig06` | Category & Seasonal Dynamics |
| `fig07` | K-Means: Choosing Optimal Clusters (Elbow + Silhouette) |
| `fig08` | Customer Segments in PCA Space + Heatmap |
| `fig09` | ML Model Performance Dashboard |
| `fig10` | Retention Strategy Dashboard |
| `fig11` | Promotional Sunset Plan |
| `fig12` | Ideal Customer Profile vs. General Population |

---

## Key Findings

1. **Promo dependency is real but not universal.** Subscribed customers show meaningfully lower dependency scores, validating subscription as an organic-loyalty lever. A sharp discount removal from high-dependency, low-tenure customers will cause volume loss without CLV recovery.

2. **Satisfaction is the strongest leading indicator of organic value.** Customers with rating ≥ 4.0 have higher CLV proxies and lower promo dependency. Investment in post-purchase experience has a measurable downstream effect on margin.

3. **Geographic opportunity is concentrated.** Several US states show above-median spend and below-median promo reliance — these are the brand's beachhead markets for a no-discount growth strategy.

4. **ML models confirm feature validity.** The best classifier achieves AUC > 0.85, confirming that the engineered features are genuinely predictive of customer loyalty and are not statistical noise.

5. **The ideal customer is actionable.** Top-loyalty customers skew older (45+), are subscribed, prefer Credit Card or PayPal, buy Accessories and Outerwear, and shop Weekly or Bi-Weekly. This profile is specific enough for a marketing team to run lookalike targeting today.

---

### Locally

```bash
# 1. Clone or download the project files
# 2. Install dependencies
pip install -r requirements.txt

# 3. Place Dataset.csv in the same directory, then run
python customer_intelligence_analysis.py
```

---

## Project Structure

```
├── customer_intelligence_analysis.py   # Main analysis script
├── cleaned_engineered_dataset.csv      # Output: cleaned + engineered data
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── fig01_dataset_overview.png
├── fig02_engineered_features.png
├── fig03_value_tier_analysis.png
├── fig04_promo_vs_loyalty.png
├── fig05_geographic_analysis.png
├── fig06_category_season.png
├── fig07_kmeans_elbow.png
├── fig08_segments_pca.png
├── fig09_ml_dashboard.png
├── fig10_retention_strategy.png
├── fig11_promo_sunset.png
└── fig12_ideal_customer.png
```

---

### Output Images

![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_01.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_02.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_03.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_04.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_05.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_06.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_07.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_08.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_09.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_10.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_11.png)
![Image Alt](https://github.com/nikunj-max/Decoding-the-Customer-Value/blob/main/Image_12.png)

---
