"""Reusable regime fitting and forecasting utilities.

The helpers support the Gaussian HMM used in Mixture.ipynb and generic regime
labels produced by other notebooks, such as Supervised_Macro_RG.ipynb.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.ensemble import RandomForestRegressor


@dataclass
class OLSForecastResults:
    baseline_mse: float
    regime_mse: float
    baseline_predictions: pd.Series
    regime_predictions: pd.Series


@dataclass
class RandomForestForecastResults:
    baseline_mse: float
    regime_mse: float
    baseline_predictions: pd.Series
    regime_predictions: pd.Series


@dataclass
class ChronologicalSplit:
    features_train: pd.DataFrame
    features_test: pd.DataFrame
    target_train: pd.Series
    target_test: pd.Series
    split: int


@dataclass
class PortfolioMetrics:
    cumulative_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    maximum_drawdown: float
    turnover: float


@dataclass
class PortfolioBacktest:
    weights: pd.DataFrame
    returns: pd.Series
    metrics: PortfolioMetrics


@dataclass
class PortfolioBacktestComparison:
    equal_weight: PortfolioBacktest
    market_cap_weight: PortfolioBacktest
    forecast_aware: PortfolioBacktest | None = None


@dataclass
class HMMFit:
    means: np.ndarray
    variances: np.ndarray
    transition: np.ndarray
    final_posterior: np.ndarray
    likelihoods: list[float]
    converged: bool
    train_probabilities: np.ndarray


def hmm_log_emissions(
    observations: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    """Calculate log Gaussian emission densities for diagonal covariance states."""
    return np.column_stack([
        multivariate_normal.logpdf(
            observations,
            mean=mean,
            cov=np.diag(variance),
        )
        for mean, variance in zip(means, variances)
    ])


def filter_gaussian_hmm(
    observations: np.ndarray,
    initial: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
    transition: np.ndarray,
) -> np.ndarray:
    """Return one-step filtered state probabilities for a sequence."""
    emissions = hmm_log_emissions(observations, means, variances)
    probabilities = np.empty_like(emissions)

    log_initial_posterior = emissions[0] + np.log(initial)
    probabilities[0] = np.exp(
        log_initial_posterior - logsumexp(log_initial_posterior)
    )

    for t in range(1, len(observations)):
        predicted = probabilities[t - 1] @ transition
        log_posterior = emissions[t] + np.log(predicted)
        probabilities[t] = np.exp(log_posterior - logsumexp(log_posterior))

    return probabilities


def fit_gaussian_hmm(
    observations: np.ndarray,
    mixture,
    max_iter: int = 200,
    tolerance: float = 1e-5,
) -> HMMFit:
    """Fit a diagonal-covariance Gaussian HMM initialized from a GMM fit."""
    means = mixture.means_.copy()
    variances = mixture.covariances_.copy()
    initial = mixture.weights_.copy()
    n_states = mixture.n_components
    transition = 0.8 * np.eye(n_states) + 0.2 / n_states
    likelihoods: list[float] = []
    forward = None
    converged = False

    for iteration in range(max_iter + 1):
        log_transition = np.log(transition)
        emissions = hmm_log_emissions(observations, means, variances)

        forward = np.empty_like(emissions)
        forward[0] = np.log(initial) + emissions[0]
        for t in range(1, len(observations)):
            forward[t] = emissions[t] + logsumexp(
                forward[t - 1, :, None] + log_transition,
                axis=0,
            )

        likelihood = logsumexp(forward[-1])
        converged = bool(
            likelihoods and abs(likelihood - likelihoods[-1]) < tolerance
        )
        likelihoods.append(likelihood)
        if converged or iteration == max_iter:
            break

        backward = np.zeros_like(forward)
        for t in range(len(observations) - 2, -1, -1):
            backward[t] = logsumexp(
                log_transition
                + emissions[t + 1]
                + backward[t + 1],
                axis=1,
            )

        state_weights = np.exp(forward + backward - likelihood)
        transition_weights = np.exp(
            forward[:-1, :, None]
            + log_transition
            + emissions[1:, None, :]
            + backward[1:, None, :]
            - likelihood
        )

        initial = state_weights[0] + 1e-12
        initial /= initial.sum()
        transition = transition_weights.sum(axis=0) + 1e-12
        transition /= transition.sum(axis=1, keepdims=True)

        occupancy = state_weights.sum(axis=0)
        means = (state_weights.T @ observations) / occupancy[:, None]
        centered = observations[:, None, :] - means
        variances = (
            np.einsum("ts,tsf->sf", state_weights, centered**2)
            / occupancy[:, None]
        )
        variances = np.maximum(variances, 1e-6)

    if forward is None:
        raise RuntimeError("HMM fitting did not create a forward sequence")

    final_posterior = np.exp(forward[-1] - logsumexp(forward[-1]))
    train_probabilities = np.exp(
        forward - logsumexp(forward, axis=1, keepdims=True)
    )

    return HMMFit(
        means=means,
        variances=variances,
        transition=transition,
        final_posterior=final_posterior,
        likelihoods=likelihoods,
        converged=converged,
        train_probabilities=train_probabilities,
    )


def make_regime_features(
    base_features: pd.DataFrame,
    regimes: pd.Series,
    drop_first: bool = True,
) -> pd.DataFrame:
    """Join factor or base features with one-hot encoded hard regimes."""
    aligned_regimes = regimes.reindex(base_features.index)
    dummies = pd.get_dummies(
        aligned_regimes,
        prefix="regime",
        drop_first=drop_first,
    ).astype(int)
    return base_features.join(dummies)


def chronological_split(
    features: pd.DataFrame,
    target: pd.Series,
    train_fraction: float = 0.8,
) -> ChronologicalSplit:
    """Split aligned feature and target data chronologically."""
    aligned_features, aligned_target = features.align(target, join="inner", axis=0)
    split = int(len(aligned_features) * train_fraction)

    return ChronologicalSplit(
        features_train=aligned_features.iloc[:split],
        features_test=aligned_features.iloc[split:],
        target_train=aligned_target.iloc[:split],
        target_test=aligned_target.iloc[split:],
        split=split,
    )


def mean_squared_error(actual: pd.Series | np.ndarray, predicted) -> float:
    actual_values = np.asarray(actual)
    predicted_values = np.asarray(predicted)
    return float(np.mean((actual_values - predicted_values) ** 2))


def run_ols_regime_comparison(
    base_features: pd.DataFrame,
    target: pd.Series,
    regimes: pd.Series,
    train_fraction: float = 0.8,
) -> OLSForecastResults:
    """Compare OLS with and without hard regime indicator features."""
    regime_features = make_regime_features(base_features, regimes)

    base_split = chronological_split(base_features, target, train_fraction)
    regime_split = chronological_split(regime_features, target, train_fraction)

    baseline = sm.OLS(
        base_split.target_train,
        sm.add_constant(base_split.features_train, has_constant="add"),
    ).fit()
    augmented = sm.OLS(
        regime_split.target_train,
        sm.add_constant(regime_split.features_train, has_constant="add"),
    ).fit()

    baseline_predictions = pd.Series(
        baseline.predict(sm.add_constant(base_split.features_test, has_constant="add")),
        index=base_split.features_test.index,
        name="OLS baseline",
    )
    regime_predictions = pd.Series(
        augmented.predict(sm.add_constant(regime_split.features_test, has_constant="add")),
        index=regime_split.features_test.index,
        name="OLS with regime",
    )

    baseline_mse = mean_squared_error(base_split.target_test, baseline_predictions)
    regime_mse = mean_squared_error(regime_split.target_test, regime_predictions)

    return OLSForecastResults(
        baseline_mse=baseline_mse,
        regime_mse=regime_mse,
        baseline_predictions=baseline_predictions,
        regime_predictions=regime_predictions,
    )


def run_random_forest_regime_comparison(
    base_features: pd.DataFrame,
    target: pd.Series,
    regimes: pd.Series,
    train_fraction: float = 0.8,
    random_state: int = 0,
) -> RandomForestForecastResults:
    """Compare Random Forest with and without hard regime indicator features."""
    regime_features = make_regime_features(base_features, regimes)

    base_split = chronological_split(base_features, target, train_fraction)
    regime_split = chronological_split(regime_features, target, train_fraction)

    baseline = RandomForestRegressor(random_state=random_state).fit(
        base_split.features_train,
        base_split.target_train,
    )
    augmented = RandomForestRegressor(random_state=random_state).fit(
        regime_split.features_train,
        regime_split.target_train,
    )

    baseline_predictions = pd.Series(
        baseline.predict(base_split.features_test),
        index=base_split.features_test.index,
        name="Random Forest baseline",
    )
    regime_predictions = pd.Series(
        augmented.predict(regime_split.features_test),
        index=regime_split.features_test.index,
        name="Random Forest with regime",
    )

    baseline_mse = mean_squared_error(base_split.target_test, baseline_predictions)
    regime_mse = mean_squared_error(regime_split.target_test, regime_predictions)

    return RandomForestForecastResults(
        baseline_mse=baseline_mse,
        regime_mse=regime_mse,
        baseline_predictions=baseline_predictions,
        regime_predictions=regime_predictions,
    )


def portfolio_metrics(
    returns: pd.Series,
    weights: pd.DataFrame,
    periods_per_year: int = 12,
    risk_free_rate: float = 0.0,
) -> PortfolioMetrics:
    """Calculate return, risk, drawdown, and turnover statistics."""
    clean_returns = returns.dropna()
    if len(clean_returns) == 0:
        raise ValueError("Portfolio returns are empty")

    wealth = (1 + clean_returns).cumprod()
    cumulative_return = float(wealth.iloc[-1] - 1)
    annualized_return = float(wealth.iloc[-1] ** (periods_per_year / len(clean_returns)) - 1)
    annualized_volatility = float(clean_returns.std(ddof=1) * np.sqrt(periods_per_year))

    excess_periodic = clean_returns - risk_free_rate / periods_per_year
    sharpe_denominator = clean_returns.std(ddof=1)
    sharpe_ratio = (
        float(np.sqrt(periods_per_year) * excess_periodic.mean() / sharpe_denominator)
        if sharpe_denominator > 0
        else 0.0
    )

    running_peak = wealth.cummax()
    maximum_drawdown = float((wealth / running_peak - 1).min())

    weight_changes = weights.reindex(clean_returns.index).diff().abs().sum(axis=1)
    turnover = float(weight_changes.sum() / len(clean_returns))

    return PortfolioMetrics(
        cumulative_return=cumulative_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=sharpe_ratio,
        maximum_drawdown=maximum_drawdown,
        turnover=turnover,
    )


def equal_weight_portfolio(monthly_returns: pd.DataFrame) -> PortfolioBacktest:
    """Construct a monthly rebalanced equal-weight sector portfolio."""
    returns = monthly_returns.dropna(how="all")
    available_counts = returns.notna().sum(axis=1).clip(lower=1)
    weights = returns.notna().astype(float).div(available_counts, axis=0)
    weights = weights.reindex(monthly_returns.index).fillna(0.0)
    portfolio_returns = (monthly_returns.fillna(0.0) * weights).sum(axis=1)

    return PortfolioBacktest(
        weights=weights,
        returns=portfolio_returns,
        metrics=portfolio_metrics(portfolio_returns, weights),
    )


def market_cap_portfolio(
    monthly_returns: pd.DataFrame,
    market_caps: pd.DataFrame | None = None,
) -> PortfolioBacktest:
    """Construct a market-cap portfolio, or a lagged-cumulative-capital proxy."""
    returns = monthly_returns.fillna(0.0)
    weights = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)

    if market_caps is not None:
        aligned_caps = market_caps.reindex(index=returns.index, columns=returns.columns)
        for i, date in enumerate(returns.index):
            caps = aligned_caps.iloc[i].shift(0)
            caps = caps.where(caps.notna() & (caps > 0), 0.0)
            total = caps.sum()
            weights.loc[date] = caps / total if total > 0 else 1.0 / len(returns.columns)
    else:
        capital = pd.Series(1.0, index=returns.columns)
        for i, date in enumerate(returns.index):
            weights.loc[date] = capital / capital.sum()
            capital = capital * (1.0 + returns.iloc[i])

    portfolio_returns = (returns * weights.fillna(0.0)).sum(axis=1)
    return PortfolioBacktest(
        weights=weights.fillna(0.0),
        returns=portfolio_returns,
        metrics=portfolio_metrics(portfolio_returns, weights.fillna(0.0)),
    )


def forecast_aware_portfolio(
    monthly_returns: pd.DataFrame,
    forecasts: pd.DataFrame,
    top_n: int = 5,
) -> PortfolioBacktest:
    """Build a long-only top-N portfolio from one-month-ahead forecasts."""
    forecasts = forecasts.reindex(index=monthly_returns.index, columns=monthly_returns.columns)
    weights = pd.DataFrame(0.0, index=monthly_returns.index, columns=monthly_returns.columns)

    for date in monthly_returns.index:
        current_forecasts = forecasts.loc[date].dropna()
        if len(current_forecasts) == 0:
            continue
        selected = current_forecasts.nlargest(min(top_n, len(current_forecasts))).index
        weights.loc[date, selected] = 1.0 / len(selected)

    portfolio_returns = (monthly_returns.fillna(0.0) * weights).sum(axis=1)
    return PortfolioBacktest(
        weights=weights,
        returns=portfolio_returns,
        metrics=portfolio_metrics(portfolio_returns, weights),
    )


def backtest_sector_portfolios(
    monthly_returns: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
    market_caps: pd.DataFrame | None = None,
    top_n: int = 5,
) -> PortfolioBacktestComparison:
    """Run equal-weight, market-cap/proxy, and optional forecast-aware backtests."""
    forecast_backtest = (
        forecast_aware_portfolio(monthly_returns, forecasts, top_n=top_n)
        if forecasts is not None
        else None
    )
    return PortfolioBacktestComparison(
        equal_weight=equal_weight_portfolio(monthly_returns),
        market_cap_weight=market_cap_portfolio(monthly_returns, market_caps),
        forecast_aware=forecast_backtest,
    )
