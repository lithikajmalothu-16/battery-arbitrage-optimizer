"""
load_data.py
------------
ONE entry point for the whole pipeline. Switch data sources with one word.

    from load_data import load_data
    df = load_data("synthetic")   # built-in generator (works anywhere)
    df = load_data("eia")         # real EIA demand-driven prices (needs key)

Both return an identically-shaped DataFrame:
    columns = [price, hour, dayofweek, is_weekend, temp]
    index   = hourly timestamps
So features_dayahead.py / optimizer.py / forecast_dayahead.py / backtest.py
never need to know or care where the data came from.
"""

from data import generate_prices


def load_data(source="synthetic", **kwargs):
    if source == "synthetic":
        return generate_prices(**kwargs)
    elif source == "eia":
        # Imported lazily so the synthetic path needs no network libs/keys.
        from eia_loader import load_eia_as_pipeline_df
        return load_eia_as_pipeline_df(**kwargs)
    else:
        raise ValueError(f"Unknown source '{source}'. Use 'synthetic' or 'eia'.")


if __name__ == "__main__":
    df = load_data("synthetic")
    print("synthetic ->", df.shape, list(df.columns))
