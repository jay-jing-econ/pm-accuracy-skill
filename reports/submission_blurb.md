# Submission blurb (about 150 words)

**What I predicted.** Using 588 million Polymarket trades, I asked how accurate prediction-market prices are and whether a trader's skill is visible early. I labelled 18,572 market series with an LLM, measured calibration by topic, tested whether a model can beat the price, and scored wallets from their first ten trades.

**Why this approach.** Each step has a production analogue: categorising free text, checking that a score is calibrated, and underwriting a new account from its first transactions. Baselines are the raw price, a recalibrated price, and a one-feature heuristic; challengers are logistic regression and LightGBM.

**How I validated it.** One time split fixed in advance, event-clustered bootstrap intervals, pre-registered metrics, and automated leakage tests. Prices are off by 0.5 points on average, and LightGBM does not beat them out of sample (Brier −0.30%, interval includes zero). Early behaviour does predict later profitability: AUC 0.61, with the top-scored tenth 1.9× as likely to be profitable.
