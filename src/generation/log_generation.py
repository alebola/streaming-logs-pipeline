from __future__ import annotations
import argparse
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from faker import Faker
import pyarrow as pa
import pyarrow.parquet as pq


# Config & helpers

CATEGORIES = [
    "music", "sports", "news", "gaming", "movies", "education",
    "lifestyle", "kids", "science", "travel", "food"
]
EVENT_TYPES = ["start", "progress", "pause", "resume", "complete"]
DEVICES = ["mobile", "desktop", "tablet", "tv", "console"]
COUNTRIES = ["US", "BR", "MX", "AR", "CO", "ES", "FR", "DE", "IT", "GB"]

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def daterange(start: datetime, days: int) -> Iterable[datetime]:
    for d in range(days):
        yield (start + timedelta(days=d)).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)

@dataclass
class GenerationSpec:
    start_date: str          
    days: int                
    rows_per_day: int        
    seed: int = 42
    out_dir: str = "data/bronze/raw"
    write_csv: bool = False
    write_parquet: bool = True
    chunk_size: int = 1_000_000  
    gzip_csv: bool = True

    def start_dt(self) -> datetime:
        return datetime.strptime(self.start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)


# Genera logs sintéticos de streaming 
class LogGenerator:

    def __init__(self, spec: GenerationSpec):
        self.spec = spec
        self.faker = Faker()
        Faker.seed(spec.seed)
        random.seed(spec.seed)
        np.random.seed(spec.seed)


    def run(self) -> None:
        ensure_dir(self.spec.out_dir)

        for day_dt in daterange(self.spec.start_dt(), self.spec.days):
            n = self.spec.rows_per_day
            print(f"[generation] {day_dt.date()} -> {n:,} filas")
            self._generate_day(day_dt, n)


    def _generate_day(self, day_dt: datetime, n: int) -> None:
        # Particiones: /event_date=YYYY-MM-DD/...
        part_dir = os.path.join(self.spec.out_dir, f"event_date={day_dt.date()}")
        ensure_dir(part_dir)

        # Cantidad de chunks
        chunks = math.ceil(n / self.spec.chunk_size)

        # Pre-distribuciones 
        # - categorías con distribución tipo Zipf
        cat_weights = self._zipf_weights(len(CATEGORIES), s=1.2)
        # - países sesgados
        country_weights = self._normalize([0.25, 0.18, 0.12, 0.05, 0.05, 0.1, 0.08, 0.06, 0.06, 0.05])
        # - dispositivos
        device_weights = self._normalize([0.55, 0.22, 0.12, 0.07, 0.04])
        # - tipo de evento
        event_weights  = self._normalize([0.15, 0.45, 0.1, 0.1, 0.2])

        # Sesiones: cada user puede tener varias por día
        users_pool = self._generate_user_pool(n_events=n)

        parquet_writer: pq.ParquetWriter | None = None
        if self.spec.write_parquet:
            schema = pa.schema([
                ("event_time", pa.timestamp("ns", tz="UTC")),
                ("user_id", pa.string()),
                ("video_id", pa.string()),
                ("category", pa.string()),
                ("event_type", pa.string()),
                ("device", pa.string()),
                ("country", pa.string()),
                ("watch_time_sec", pa.int32()),
                ("session_id", pa.string()),
            ])
            parquet_path = os.path.join(part_dir, "data.parquet")
            parquet_writer = pq.ParquetWriter(parquet_path, schema=schema, compression="snappy")

        try:
            written = 0
            for i in range(chunks):
                size = min(self.spec.chunk_size, n - written)
                df = self._make_chunk(
                    day_dt=day_dt,
                    size=size,
                    users_pool=users_pool,
                    cat_weights=cat_weights,
                    event_weights=event_weights,
                    device_weights=device_weights,
                    country_weights=country_weights,
                )
                if self.spec.write_parquet:
                    table = pa.Table.from_pandas(df, preserve_index=False)
                    parquet_writer.write_table(table)

                if self.spec.write_csv:
                    fname = f"data_{i:04d}.csv"
                    if self.spec.gzip_csv:
                        fname += ".gz"
                    df.to_csv(os.path.join(part_dir, fname), index=False, compression=("gzip" if self.spec.gzip_csv else None))

                written += size
                if written >= n:
                    break
        finally:
            if parquet_writer is not None:
                parquet_writer.close()

    # Creación de un chunk de datos
    def _make_chunk(
        self,
        day_dt: datetime,
        size: int,
        users_pool: List[str],
        cat_weights: List[float],
        event_weights: List[float],
        device_weights: List[float],
        country_weights: List[float],
    ) -> pd.DataFrame:

        # event_time dentro del día con picos (8-10, 19-22)
        seconds_in_day = 24 * 3600
        # mezcla de dos gaussianas truncadas para picos
        peak_hours = np.concatenate([
            np.random.normal(loc=9*3600, scale=1.5*3600, size=int(size*0.45)),
            np.random.normal(loc=20*3600, scale=2*3600, size=size - int(size*0.45)),
        ])
        peak_hours = np.clip(peak_hours, 0, seconds_in_day-1).astype(int)
        event_time = [day_dt + timedelta(seconds=int(s)) for s in peak_hours]

        user_ids = np.random.choice(users_pool, size=size, replace=True)
        session_ids = self._sessionize(user_ids)

        # videos: 200k posibles, más probables los recientes
        video_ids = [f"v_{x}" for x in np.random.randint(1, 200_001, size=size)]

        categories = np.random.choice(CATEGORIES, size=size, p=cat_weights)
        event_types = np.random.choice(EVENT_TYPES, size=size, p=event_weights)
        devices = np.random.choice(DEVICES, size=size, p=device_weights)
        countries = np.random.choice(COUNTRIES, size=size, p=country_weights)

        # watch_time condicionado por tipo de evento y categoría
        base = np.random.gamma(shape=2.0, scale=30.0, size=size)  # media ~60s
        # boosts
        base += np.where(event_types == "complete", np.random.gamma(3.0, 40.0, size), 0)
        base += np.where(categories == "education", np.random.gamma(1.5, 20.0, size), 0)
        watch_time = np.clip(base, 1, 60*60).astype(np.int32)

        df = pd.DataFrame({
            "event_time": event_time,
            "user_id": user_ids.astype(str),
            "video_id": video_ids,
            "category": categories,
            "event_type": event_types,
            "device": devices,
            "country": countries,
            "watch_time_sec": watch_time,
            "session_id": session_ids,
        })

        df.sort_values("event_time", inplace=True, ignore_index=True)
        return df

    # Generador de usuarios
    def _generate_user_pool(self, n_events: int) -> List[str]:
        # relación ~ 1 usuario cada 8–12 eventos
        n_users = max(1, int(n_events / random.randint(8, 12)))
        return [f"u_{i}" for i in range(1, n_users + 1)]

    def _sessionize(self, user_ids: np.ndarray) -> np.ndarray:
        # cada user produce sesiones con longitud geométrica media ~6 eventos
        sessions = []
        last_for_user: dict[str, Tuple[str, int]] = {}  # user -> (session_id, len)
        for u in user_ids:
            sid, ln = last_for_user.get(u, (None, 0))
            if sid is None or ln >= np.random.geometric(p=1/6):
                sid = f"s_{u}_{self._rand_token(8)}"
                ln = 0
            ln += 1
            last_for_user[u] = (sid, ln)
            sessions.append(sid)
        return np.array(sessions, dtype=object)

    @staticmethod
    def _rand_token(n: int) -> str:
        alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
        return "".join(random.choices(alphabet, k=n))

    @staticmethod
    def _zipf_weights(n: int, s: float = 1.2) -> List[float]:
        ranks = np.arange(1, n + 1)
        weights = 1 / np.power(ranks, s)
        weights /= weights.sum()
        return weights.tolist()

    @staticmethod
    def _normalize(x: List[float]) -> List[float]:
        s = float(sum(x))
        return [v / s for v in x]


# CLI

def parse_args() -> GenerationSpec:
    p = argparse.ArgumentParser(description="Synthetic streaming logs generator (CSV/Parquet).")
    p.add_argument("--start-date", default="2024-01-01", help="YYYY-MM-DD (UTC)")
    p.add_argument("--days", type=int, default=1)
    p.add_argument("--rows-per-day", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="data/bronze/raw")
    p.add_argument("--chunk-size", type=int, default=1_000_000)
    p.add_argument("--csv", action="store_true", help="Write CSV (gz).")
    p.add_argument("--no-parquet", action="store_true", help="Disable Parquet output.")
    args = p.parse_args()

    return GenerationSpec(
        start_date=args.start_date,
        days=args.days,
        rows_per_day=args.rows_per_day,
        seed=args.seed,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        write_csv=args.csv,
        write_parquet=not args.no_parquet,
    )


def main():
    spec = parse_args()
    gen = LogGenerator(spec)
    gen.run()


if __name__ == "__main__":
    main()
