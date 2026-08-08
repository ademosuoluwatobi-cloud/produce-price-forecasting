# Produce Price Forecasting for Nigerian Markets

Forecasting retail prices for tomatoes, onions and peppers across four Nigerian market centres,
one to twelve weeks ahead — benchmarked against the naive rules a trader already uses, and
validated on a strictly future window.

**3MTT Data Science NextGen Capstone · Cohort 1** · Oluwatobi Ademosu

<!-- TODO before submitting: paste your unlisted YouTube link, and the app URL if you build one -->
🎥 **[2-minute demo video](PASTE_LINK)**

---

## The problem

A trader in Mile 12 buying a consignment of tomatoes commits capital weeks before the price is
known, and perishables cannot be held to wait out a bad week. Seasonal harvest cycles, fuel costs
and transport bottlenecks push retail prices through swings large enough to erase a season's
margin — and the people most exposed have no forecast beyond what happened last week.

This project asks a specific question: **can a model beat "last week's price" by enough to be
worth acting on, and how far ahead does that hold?**

## Headline result

One week ahead, on a strictly chronological holdout (train to June 2023, test July 2023 – December 2024):

| Model | MAE (₦/kg) | RMSE (₦/kg) | MAPE | R² | **Skill vs naive** |
|---|---|---|---|---|---|
| **Linear Regression** | **24.10** | 30.40 | 3.28% | 0.9354 | **+38.3%** |
| Random Forest Regressor | 35.51 | 45.36 | 4.74% | 0.8561 | +9.1% |
| Rolling mean (4 weeks) | 37.80 | 47.84 | 5.09% | 0.8399 | +3.2% |
| *Naive — last observed price* | *39.06* | *49.98* | *5.27%* | *0.8253* | *0.0* |
| Seasonal naive (4 weeks) | 52.12 | 65.25 | 6.98% | 0.7022 | −33.4% |
| Decision Tree Regressor | 55.88 | 71.11 | 7.55% | 0.6463 | −43.1% |

Rolling-origin cross-validation, 5 folds: Linear **24.14 ± 0.47 ₦**, Random Forest 37.92 ± 1.58 ₦.

**The R² is not the headline.** The naive random walk scores 0.8253 on this data, so a high R²
mostly reflects the target's own autocorrelation. The number that matters is the **38% reduction in
absolute error** against the rule a trader already applies.

The dataset's noise term implies a theoretical best-possible MAE of **₦23.94**. The winning model
reaches ₦24.10 — within ₦0.16 of the irreducible floor, which means the remaining error is
randomness rather than a modelling deficiency.

### Accuracy by planning horizon

A model that needs last week's price to predict this week's is not a planning tool. Value starts at
four to twelve weeks, the window in which stock can actually be moved.

| Model | 1 week | 4 weeks | 12 weeks |
|---|---|---|---|
| **Linear Regression** | **24.10** | **24.11** | **24.20** |
| Random Forest Regressor | 35.51 | 35.22 | 78.49 |
| *Naive — last observed* | *39.06* | *52.12* | *114.69* |
| Rolling mean (4 weeks) | 37.80 | 59.07 | 123.13 |

The naive rule's error grows 2.9× between one and twelve weeks. A trend-and-seasonality model holds
flat. That widening gap is the business case: the further out the decision, the more the model is
worth.

## Repository structure

```text
produce-price-forecasting/
├── data/
│   └── wfp_food_prices_nga_simulated.csv
├── models/
│   ├── produce_price_rf_model.pkl
│   ├── produce_price_scaler.pkl
│   └── model_card.json
├── notebooks/
│   ├── 01_Pipeline_and_Modelling.ipynb        # cleaning, EDA, features, models, evaluation
│   └── 02_Validation_and_Benchmarking.ipynb   # extended validation and error analysis
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Approach

**Data.** Weekly price observations for three commodities across Lagos (Mile 12), Kano (Dawanau),
Ibadan (Bodija) and Abuja (Utako) — twelve independent market–commodity series, 4,380 records
spanning 2018 to 2024, following the WFP/HDX Nigeria schema.

> **On the dataset — stated plainly.** This release uses a *synthetic* series generated to the WFP
> schema, not field observations. It functions as a controlled benchmark harness: because the noise
> term is known, the theoretical error floor is known too, which is a diagnostic real data cannot
> provide. Every accuracy figure here describes how well the pipeline recovers a defined process,
> not real-world forecasting performance. Migration to the live
> [WFP Nigeria price database](https://data.humdata.org/dataset/wfp-food-prices-for-nigeria) is the
> first item on the roadmap.

**Features.** Calendar terms with cyclical sine/cosine month encoding, price lags at 1/2/4/12
periods, 4- and 12-week rolling means, a rolling standard deviation, and a momentum term. Every
feature is shifted by at least the forecast horizon *within its own series*, so nothing unavailable
at forecast time can reach the model.

**Validation.** A date-based chronological split with three assertions enforcing that no training
row post-dates any test row, that all markets and commodities appear on both sides, and that
neither partition is empty. Plus 5-fold rolling-origin cross-validation.

**Uncertainty.** Prediction intervals from the spread of individual tree votes — 86.5% empirical
coverage against a nominal 90% band, average width ±₦148/kg. The gap is reported rather than
assumed: tree-vote spread captures model variance but not observation noise, so this style of
interval runs narrower than its nominal level.

## What this model cannot do

- **The data is synthetic.** Accuracy figures are not evidence of real-world performance.
- **Tree ensembles cannot extrapolate.** They average training targets, so on an upward-trending
  series they are structurally biased low outside the training range. This is why the linear model
  wins here — and why that ranking would likely reverse on real data with regime breaks.
- **No exogenous drivers.** Fuel price, exchange rate, rainfall and conflict all move produce
  prices; none are inputs.
- **Shocks are not forecastable from price history alone.** A subsidy removal or border closure
  will break this model without warning first.
- **Scope:** retail prices only, for the commodities and markets in the training set, out to twelve
  weeks.

## A note on what changed in v2

The first working version of this project reported an R² of 0.9471 and a MAE of ₦28.70. Those
numbers came from a split that sorted by market before slicing by row position — which produced a
*geographic* holdout labelled as chronological, with the test set falling 100% in Lagos across the
same seven-year span as training. It ran without error and looked excellent.

Three interpretation paragraphs also described patterns the data did not contain, including a
north–south price divide in a dataset whose generating process has no market term at all.

v2 fixes the split, adds the baselines that put any metric in context, evaluates across three
horizons, and generates every figure quoted in prose from a variable rather than by hand. The
corrected numbers are lower and considerably more defensible. Documenting that correction openly is
part of the submission, not an embarrassment to it.

## Reproducing

```bash
git clone https://github.com/ademosuoluwatobi-cloud/produce-price-forecasting.git
cd produce-price-forecasting
pip install -r requirements.txt
jupyter lab
```

Run `01_Pipeline_and_Modelling.ipynb` first, then `02_Validation_and_Benchmarking.ipynb`.

Verified on **Python 3.12, pandas 3.0, scikit-learn 1.8, seaborn 0.13**. Serialised artefacts are
version-sensitive: scikit-learn changed the tree-ensemble pickle format at 1.4, so loading the
`.pkl` under an older major version raises an `incompatible dtype` error. The exact training
versions are recorded in `models/model_card.json`.

## Roadmap

- [ ] Rerun the full pipeline on the real WFP Nigeria extract from HDX, rescaling lags for monthly
      rather than weekly sampling
- [ ] Model week-over-week change instead of price level, giving ensembles a stationary space where
      their leaf averages remain valid
- [ ] Add exogenous drivers: fuel price, NGN/USD, rainfall
- [ ] Hybrid model — linear trend plus ensemble on the residuals
- [ ] Deploy an interactive forecast tool, with an SMS interface for traders without smartphones

## Author

**Oluwatobi Ademosu** — 3MTT Data Science NextGen Cohort 1
<!-- Add LinkedIn / GitHub / email here -->

## Licence

MIT — see `LICENSE`. Dataset schema follows the World Food Programme price database, published on
the Humanitarian Data Exchange.
