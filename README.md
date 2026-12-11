# Macroeconomic Regime Identification and Systematic Sector Rotation

## 1. Motivation and Research Objective

Financial markets operate across distinct macroeconomic environments characterized by changes in economic growth, inflation, monetary policy, and financial conditions. The implications of macroeconomic news for asset prices may depend on the prevailing regime and differ substantially across sectors of the equity market.

**Research question:** Can macroeconomic regime identification improve our understanding and prediction of sector-specific equity returns and market reactions to macroeconomic news, and can this information be exploited through a systematic sector rotation strategy?

## 2. Economic Hypotheses

The central hypothesis is that the same macroeconomic announcement may have different implications for equity valuations depending on the prevailing economic environment.

For example, stronger-than-expected employment growth may support equity valuations during a recession through improved expectations of aggregate demand and corporate earnings. During a period of elevated inflation, however, the same announcement may increase expectations of monetary tightening and negatively affect interest-rate-sensitive sectors.

We focus on three principal asset-pricing channels:

- **Cash-flow expectations:** changes in aggregate demand, consumption, production, corporate revenues, and profitability.
- **Policy reaction functions:** changes in expectations regarding the Federal Reserve's response to inflation, employment, and growth developments.
- **Discount rates:** changes in expected interest rates, financing costs, and risk premia.

We hypothesize that sector-specific exposures to these channels generate heterogeneous return and volatility patterns across regimes. The potential informational advantage is a better interpretation of macroeconomic news conditional on the prevailing economic state, rather than an assumption that the strategy can forecast announcements better than the market.

## 3. Data

We will use 148 raw features and a monthly master sample spanning July 1990 through October 2026.

| Data category | Variables | Source | Frequency |
| --- | --- | --- | --- |
| Economic growth | Industrial production, payrolls, real income, capacity utilization, housing | FRED, BLS, BEA | Monthly / quarterly |
| Inflation | CPI, PCE, PPI, inflation expectations | FRED, BLS, BEA | Monthly |
| Financial conditions | Financial conditions indices, interest rates, credit spreads | FRED / Federal Reserve | Weekly / monthly |
| Yield curve | U.S. Treasury yields and principal components | Existing ML II dataset; updated source to be confirmed | Monthly model inputs |
| Equity markets | Broad market benchmark and sector / industry ETF total returns | Existing ML II data sources; updated source to be confirmed | Daily / monthly |
| Risk factors | Fama–French five factors and risk-free rate | Kenneth French Data Library | Monthly |
| Macroeconomic events | CPI and employment report release dates and values; PCE and FOMC announcements if feasible | BLS, BEA, Federal Reserve | Event dates |

ETFs will enter the analysis only when sufficient historical information is available.

Macroeconomic regime estimation and portfolio allocation will primarily use monthly data. Where feasible, first-release data, ALFRED vintages, and actual publication dates will be used to avoid look-ahead bias.

## 4. Methodology

### 4.1. Macroeconomic Regime Identification

We propose comparing the following approaches:

| Approach | Description |
| --- | --- |
| Growth–inflation quadrants | Retain the original ML II framework, using PCA-based growth and inflation factors and rolling standardized thresholds to identify four economic regimes. |
| Financial Conditions Index (FCI) | Construct regimes using predetermined or training-sample thresholds for an observable financial conditions index. |
| Gaussian Mixture Model (GMM) | Retain the original unsupervised framework using macroeconomic and yield-curve features to estimate latent economic states and their probabilities. |
| Hidden Markov Model (HMM) | Extend the unsupervised framework to account explicitly for regime persistence and transition probabilities. |

The original growth–inflation framework distinguishes four regimes:

| Regime | Growth signal | Inflation signal |
| --- | --- | --- |
| Q1 — Goldilocks | High | Low |
| Q2 — Overheating | High | High |
| Q3 — Stagflation | Low | High |
| Q4 — Slowdown | Low | Low |

High and low refer to standardized signals relative to their historical reference levels, rather than absolute levels of GDP growth or inflation.

Our focus will be on economic interpretability, regime stability, and the incremental information provided.

### 4.2. Regime-Conditional Sector Performance

For each ETF, we will examine conditional mean returns, volatility, risk-adjusted performance, and return distributions across regimes. We will extend the original Fama–French five-factor regression to the sector level:

$$
R^e_{i,t+1}=\alpha_i+\boldsymbol{\beta}_i^\top\mathbf F_{t+1}
+\sum_{k=1}^{K-1}\gamma_{i,k}D_{k,t}+\varepsilon_{i,t+1}.
$$

Here, $D_{k,t}$ denotes an estimated regime indicator available at time $t$. We will test the joint significance of regime coefficients and assess their economic magnitude, using robust inference where appropriate. Contemporaneous factor realizations are used for explanatory analysis, not as inputs to an ex-ante return forecast.

### 4.3. Regime-Dependent Responses to Macroeconomic Announcements

We will investigate whether ETF responses to inflation and employment news differ across regimes. When announcement expectations are available, define a surprise as

$$
U_a=X_a^{\mathrm{released}}-\mathbb E_{a^-}[X_a].
$$

Using an event-window ETF return, we propose estimating

$$
R^{\mathrm{event}}_{i,a}=\sum_{k=1}^{K}D_{k,a^-}
\left(\alpha_{i,k}+\lambda_{i,k}U_a\right)+\varepsilon_{i,a},
$$

where $D_{k,a^-}$ is determined before the announcement and $\lambda_{i,k}$ measures regime-dependent sensitivity to the surprise. The regression does not include a separate common intercept.

The primary test is whether the response coefficients are equal across regimes. We will interpret the direction and magnitude of the estimated sensitivities through the proposed cash-flow, policy, and discount-rate channels. Where expectations are unavailable, descriptive announcement-window analysis will be distinguished from surprise-based inference. Daily event-window associations will not be interpreted as clean causal estimates of policy shocks.

## 5. Trading Strategy

We propose developing a systematic sector rotation strategy that adjusts portfolio allocations based on estimated macroeconomic regime probabilities and historical regime-conditional sector performance. We hypothesize that a joint assessment of economic conditions can provide incremental information about sector-specific reactions to macroeconomic developments beyond unconditional historical relationships.

Define

$$
p_{k,t}=\Pr(S_t=k\mid\mathcal F_t),\qquad
\widehat\mu_{i,k}=\widehat{\mathbb E}[R_{i,t+1}\mid S_t=k].
$$

The regime-weighted next-month return forecast is

$$
\widehat R_{i,t+1}=\sum_{k=1}^{K}p_{k,t}\widehat\mu_{i,k}.
$$

The historical conditional means will be estimated using the same signal timing as the portfolio rule and only returns observed before rebalancing. Hard classifications are a special case with binary regime probabilities.

The initial strategy will rank eligible ETFs using expected returns or risk-adjusted return forecasts, overweight the highest-ranked sectors, and rebalance monthly. 

## 6. Validation and Performance Evaluation

The strategy will be evaluated using expanding-window out-of-sample backtesting, accounting for information availability. Scaling, PCA, regime thresholds, model parameters, and return forecasts will use only information available at the decision date. For the HMM, filtered state probabilities will be used rather than full-sample smoothed probabilities.

The analysis will account for publication lags, revisions, ETF inception dates, transaction costs, and portfolio turnover. Performance will be compared against passive and equal-weighted sector ETF benchmarks.

Primary performance metrics will include cumulative returns, Sharpe ratios, and maximum drawdowns. Annualized return and volatility and turnover will also be reported. We will assess regime persistence, sensitivity to alternative model specifications, and robustness across different economic environments.

Statistical explanatory power, out-of-sample forecast accuracy, and realized trading performance will be evaluated separately. Positive results are not assumed or required.

## 7. Project Roadmap

- [ ] Update the macroeconomic and ETF datasets; verify release timing and data availability.
- [ ] Reproduce the growth–inflation and GMM regime classifications.
- [ ] Implement FCI-based classification and an HMM extension, subject to time and data availability.
- [ ] Characterize regimes and formulate sector-specific economic hypotheses.
- [ ] Analyze regime-conditional ETF performance and macroeconomic announcement responses.
- [ ] Construct and backtest a systematic sector rotation strategy.
- [ ] Discuss empirical limitations, changing economic conditions, and forward-looking strategy viability.
- [ ] Prepare the final investment white paper / prospectus proposal.


## References and Resources

- Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.
- Vrontos, S. D., Galakis, J., & Vrontos, I. D. (2021). Modeling and predicting U.S. recessions using machine learning techniques. *International Journal of Forecasting*, 37(2), 647–671.
- [FRED](https://fred.stlouisfed.org/) and [ALFRED](https://alfred.stlouisfed.org/)
- [BLS Release Calendar](https://www.bls.gov/schedule/)
- [BEA Release Calendar](https://www.bea.gov/news/schedule/full)
- [Federal Reserve FOMC Calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)
- [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)