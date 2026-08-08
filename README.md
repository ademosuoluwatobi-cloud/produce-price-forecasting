# Produce Price Forecasting — 3MTT Data Science NextGen Capstone

Forecasting retail prices for tomatoes, onions and peppers across four Nigerian market
centres, one to twelve weeks ahead.

**Oluwatobi Ademosu** · 3MTT Data Science NextGen, Cohort 1

🚀 **[Try the live forecast tool](PASTE_YOUR_STREAMLIT_URL_HERE)**
🎥 **[2-minute demo video](PASTE_YOUR_VIDEO_URL_HERE)**

---

## Two versions, and why both are here

| | |
|---|---|
| [`capstone-v1/`](capstone-v1/) | The original submission. Preserved unchanged. |
| [`capstone-v2/`](capstone-v2/) | The corrected pipeline, a second validation notebook, and the Streamlit app. **Start here.** |

v1 is kept deliberately. Building v2 meant finding two silent bugs in v1 — a train/test split
that was geographic rather than chronological, and three interpretations describing patterns
the data did not contain. Neither crashed. Both produced plausible numbers. Keeping the
original alongside the correction makes that record legible, and the correction is documented
in full in `capstone-v2/README.md`.

## Headline result

Against a strictly chronological holdout, one week ahead:

| Method | Error (₦/kg) | Skill vs naive |
|---|---|---|
| **This model** | **24.10** | **+38%** |
| Assume price holds steady | 39.06 | 0 |

At twelve weeks the naive rule degrades to ₦114.69/kg while the model holds flat — a **79%**
reduction in expected error. That widening gap is the business case.

## Running it

```bash
pip install -r requirements.txt
python -m streamlit run capstone-v2/app/app.py
```

Full setup, including rebuilding the model artefacts, is in `capstone-v2/README.md`.

## A note on the data

The prices are **synthetic**, generated to the World Food Programme's Nigeria schema rather
than observed in the field. This makes the project a controlled benchmark with a known error
floor, but the accuracy figures are not evidence of real-world forecasting performance.
Migration to the live [WFP Nigeria extract](https://data.humdata.org/dataset/wfp-food-prices-for-nigeria)
is the first item on the roadmap.

## Licence

MIT — see `LICENSE`.
