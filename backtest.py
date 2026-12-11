
"""Event-driven backtester for the rolling-mean signal.

Execution model
---------------
* Long/flat strategy. The signal computed on bar t's close is traded at bar t+1.
* Every change in position pays fee_bps + slippage_bps on traded notional.
* Optional OHLC data enables intrabar stop-loss execution.
* A stop-loss uses the stop price unless the market opens below it.
  In that case, the exit is executed at the opening price.
* After a stop-loss, the strategy waits for the signal to reset to 0.
* The drawdown kill switch closes the position and disables future trading.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from signals import rolling_mean_signal

MINUTES_PER_YEAR = 365 * 24 * 60


@dataclass
class BacktestConfig:
    fee_bps: float = 1.0
    slippage_bps: float = 1.0
    max_position: float = 1.0
    stop_loss_pct: Optional[float] = None
    max_drawdown_pct: Optional[float] = None
    periods_per_year: int = MINUTES_PER_YEAR

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "BacktestConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__) - {"walk_forward"}

        if unknown:
            raise ValueError(
                f"Unknown backtest config fields: {sorted(unknown)}"
            )

        d.pop("walk_forward", None)
        cfg = cls(**d)
        cfg.validate()
        return cfg

    def validate(self):
        if self.fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("fee_bps and slippage_bps must be >= 0")

        if not 0 < self.max_position <= 1:
            raise ValueError("max_position must be in (0, 1]")

        for name in ("stop_loss_pct", "max_drawdown_pct"):
            value = getattr(self, name)

            if value is not None and not 0 < value < 1:
                raise ValueError(
                    f"{name} must be in (0, 1) or null"
                )

        if self.periods_per_year <= 0:
            raise ValueError("periods_per_year must be positive")


def run_backtest(
    close: pd.Series,
    signal: pd.Series,
    cfg: BacktestConfig,
    open_price=None,
    low=None,
) -> Dict:
    """Simulate the strategy with optional intrabar stop-loss execution."""

    px = close.to_numpy(dtype=float)
    sig = signal.to_numpy(dtype=int)

    # Maintain compatibility with older close-only calls.
    opx = (
        px.copy()
        if open_price is None
        else np.asarray(open_price, dtype=float)
    )

    lpx = (
        px.copy()
        if low is None
        else np.asarray(low, dtype=float)
    )

    n = len(px)

    if n < 2:
        raise ValueError("Need at least 2 bars to backtest")

    if len(sig) != n or len(opx) != n or len(lpx) != n:
        raise ValueError(
            "close, signal, open_price and low must have equal lengths"
        )

    if (
        not np.isfinite(px).all()
        or not np.isfinite(opx).all()
        or not np.isfinite(lpx).all()
    ):
        raise ValueError("Price data contains non-finite values")

    if (px <= 0).any() or (opx <= 0).any() or (lpx <= 0).any():
        raise ValueError("Prices must be positive")

    if (lpx > px).any():
        raise ValueError("Low prices cannot be greater than close prices")

    cost_rate = (cfg.fee_bps + cfg.slippage_bps) / 1e4

    equity = np.ones(n)
    position = np.zeros(n)

    pos = 0.0
    eq = 1.0
    peak = 1.0

    entry_px = None
    stopped_out = False
    killed = False
    kill_bar = None

    trades: List[dict] = []

    total_cost = 0.0
    turnover = 0.0
    stops = 0

    for t in range(1, n):

        # Position decided at the previous close is held during this bar.
        position[t] = pos

        bar_exit_px = px[t]
        hit_stop = False

        # Check intrabar stop-loss using the current candle's low.
        if pos > 0 and cfg.stop_loss_pct is not None:

            stop_px = entry_px * (1 - cfg.stop_loss_pct)

            if lpx[t] <= stop_px:
                hit_stop = True

                # Handle a gap below the stop price.
                if opx[t] <= stop_px:
                    bar_exit_px = opx[t]
                else:
                    bar_exit_px = stop_px

        # Calculate the return earned during the current bar.
        # If stopped, use the actual stop execution price.
        bar_return = bar_exit_px / px[t - 1] - 1.0
        eq *= 1.0 + pos * bar_return

        # Update the portfolio peak.
        peak = max(peak, eq)

        # Check the maximum drawdown kill switch.
        if (
            not killed
            and cfg.max_drawdown_pct is not None
            and eq <= peak * (1 - cfg.max_drawdown_pct)
        ):
            killed = True
            kill_bar = t

        # A zero signal resets the stop-loss waiting condition.
        if sig[t] == 0:
            stopped_out = False

        # Determine the position for the next bar.
        if killed:
            target = 0.0

        elif hit_stop:
            target = 0.0
            stopped_out = True
            stops += 1

        elif stopped_out:
            target = 0.0

        else:
            target = (
                cfg.max_position
                if sig[t] == 1
                else 0.0
            )

        # Execute position changes and deduct transaction costs.
        if target != pos:

            traded = abs(target - pos)
            cost = traded * cost_rate * eq

            eq -= cost
            total_cost += cost
            turnover += traded

            # Open a new trade.
            if pos == 0 and target > 0:

                entry_px = px[t]

                trades.append({
                    "entry_bar": t,
                    "entry_px": px[t],
                })

            # Close an existing trade.
            elif pos > 0 and target == 0:

                trades[-1].update({
                    "exit_bar": t,
                    "exit_px": bar_exit_px,
                    "reason": (
                        "stop"
                        if hit_stop
                        else (
                            "kill"
                            if killed
                            else "signal"
                        )
                    ),
                })

                entry_px = None

            pos = target

        # Save equity after this bar's return and execution costs.
        equity[t] = eq

    # Mark any remaining open trade at the final closing price.
    if trades and "exit_bar" not in trades[-1]:

        trades[-1].update({
            "exit_bar": n - 1,
            "exit_px": px[-1],
            "reason": "end",
        })

    metrics = compute_metrics(
        equity,
        position,
        trades,
        cfg,
    )

    metrics.update(
        total_cost_pct=round(float(total_cost) * 100, 4),
        turnover=round(float(turnover), 2),
        stop_losses_hit=stops,
        kill_switch_triggered=bool(killed),
        kill_switch_bar=kill_bar,
        buy_and_hold_return_pct=round(
            float(px[-1] / px[0] - 1) * 100,
            4,
        ),
    )

    return {
        "metrics": metrics,
        "equity": equity,
        "position": position,
        "trades": trades,
    }


def compute_metrics(
    equity: np.ndarray,
    position: np.ndarray,
    trades: List[dict],
    cfg: BacktestConfig,
) -> Dict:

    rets = np.diff(equity) / equity[:-1]

    std = rets.std(ddof=1) if len(rets) > 1 else 0.0

    sharpe = (
        float(rets.mean() / std * np.sqrt(cfg.periods_per_year))
        if std > 0
        else 0.0
    )

    running_peak = np.maximum.accumulate(equity)

    max_dd = float(
        ((equity - running_peak) / running_peak).min()
    )

    trade_rets = [
        t["exit_px"] / t["entry_px"] - 1
        for t in trades
    ]

    wins = sum(r > 0 for r in trade_rets)

    return {
        "total_return_pct": round(
            float(equity[-1] - 1) * 100,
            4,
        ),
        "sharpe_annualized": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100, 4),
        "num_trades": len(trades),
        "hit_rate": (
            round(float(wins) / len(trades), 4)
            if trades
            else 0.0
        ),
        "exposure": round(
            float((position > 0).mean()),
            4,
        ),
    }


def walk_forward(
    close: pd.Series,
    windows: List[int],
    n_folds: int,
    cfg: BacktestConfig,
    open_price=None,
    low=None,
) -> Dict:
    """Anchored walk-forward validation with optional OHLC data."""

    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")

    if not windows:
        raise ValueError("walk_forward.windows must not be empty")

    n = len(close)

    if open_price is not None and len(open_price) != n:
        raise ValueError("open_price must have the same length as close")

    if low is not None and len(low) != n:
        raise ValueError("low must have the same length as close")

    fold_size = n // (n_folds + 1)

    if fold_size < max(windows) + 2:
        raise ValueError(
            "Not enough data for the requested folds and windows"
        )

    folds = []
    oos_equity = [1.0]

    for k in range(1, n_folds + 1):

        train_end = k * fold_size

        train = close.iloc[:train_end].reset_index(drop=True)

        train_open = (
            open_price.iloc[:train_end].reset_index(drop=True)
            if open_price is not None
            else None
        )

        train_low = (
            low.iloc[:train_end].reset_index(drop=True)
            if low is not None
            else None
        )

        scores = {}

        # Select the best rolling window using training data only.
        for w in windows:

            train_signal = rolling_mean_signal(train, w)

            result = run_backtest(
                train,
                train_signal,
                cfg,
                open_price=train_open,
                low=train_low,
            )

            scores[w] = result["metrics"]["sharpe_annualized"]

        best = max(scores, key=scores.get)

        # Build the signal using historical data to warm up the test fold.
        test_end = n if k == n_folds else (k + 1) * fold_size

        hist = close.iloc[:test_end].reset_index(drop=True)

        full_signal = rolling_mean_signal(hist, best)

        test_start = train_end

        test = hist.iloc[test_start:].reset_index(drop=True)

        test_signal = (
            full_signal.iloc[test_start:]
            .reset_index(drop=True)
        )

        test_open = (
            open_price.iloc[test_start:test_end].reset_index(drop=True)
            if open_price is not None
            else None
        )

        test_low = (
            low.iloc[test_start:test_end].reset_index(drop=True)
            if low is not None
            else None
        )

        res = run_backtest(
            test,
            test_signal,
            cfg,
            open_price=test_open,
            low=test_low,
        )

        oos_equity.extend(
            (
                res["equity"][1:] * oos_equity[-1]
            ).tolist()
        )

        folds.append({
            "fold": k,
            "train_bars": len(train),
            "test_bars": len(test),
            "chosen_window": best,
            "in_sample_sharpe": scores[best],
            "out_of_sample": res["metrics"],
        })

    eq = np.array(oos_equity)

    oos = compute_metrics(
        eq,
        np.ones(len(eq)),
        [],
        cfg,
    )

    return {
        "folds": folds,
        "out_of_sample_total_return_pct": oos["total_return_pct"],
        "out_of_sample_sharpe_annualized": (
            oos["sharpe_annualized"]
        ),
        "out_of_sample_max_drawdown_pct": (
            oos["max_drawdown_pct"]
        ),
    }


def config_dict(cfg: BacktestConfig) -> dict:
    return asdict(cfg)
