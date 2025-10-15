import os
import pandas as pd
from src.generation.log_generation import GenerationSpec, LogGenerator

def test_small_generation(tmp_path):
    spec = GenerationSpec(
        start_date="2024-01-01",
        days=1,
        rows_per_day=50_000,
        out_dir=tmp_path.as_posix(),
        chunk_size=10_000,
        write_parquet=True,
        write_csv=False,
        seed=7,
    )
    LogGenerator(spec).run()

    # existe partición por fecha
    pdir = tmp_path / "event_date=2024-01-01"
    assert pdir.exists()

    # parquet legible y con columnas esperadas
    import pyarrow.parquet as pq
    table = pq.read_table(pdir / "data.parquet")
    df = table.to_pandas()
    assert len(df) == 50_000
    expected_cols = {
        "event_time","user_id","video_id","category","event_type",
        "device","country","watch_time_sec","session_id"
    }
    assert expected_cols.issubset(set(df.columns))
    # tipos básicos
    assert pd.api.types.is_datetime64_any_dtype(df["event_time"])
    assert (df["watch_time_sec"] > 0).all()
