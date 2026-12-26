# Benchmarks

Environment: Intel i7-5500U (2 cores / 4 threads), Linux, Python 3.13, native Rust core. Workload: 4,000,000 one-second bars (70 trading days), AR(1) order-flow feature, 10,000 thresholds (avg ~270 trades/config). Synthetic data is used for timing only.

| engine | time | ms/config |
| --- | --- | --- |
| **Rust core (AVX2 scans + Rust thread pool)** | **14.0 s** | **1.40** |
| Rust core, 1 thread | 28.5 s | 2.85 |

Tick/L2/options, Rust-only (0.13, synthetic timing data):

| workload | Rust via Python API | Pure Rust CLI (`kolibri_rs`) |
| --- | ---: | ---: |
| 1M tick features | ~49 ms | ~65 ms |
| 1M tick quote simulation | ~23 ms | ~21 ms |
| 200k × 10 L2 features | ~42 ms | ~11 ms |
| 200k × 10 L2 simulation | ~4.8 ms | ~4.7 ms |
| 1M Black-Scholes prices | ~592 ms | **~109 ms** |
| 1M greeks sets | ~549 ms | **~156 ms** |
| 100k implied volatilities | ~112 ms | **~70 ms** |
| 100k bars × 4-leg iron condor backtest | **~53 ms** | **~2 ms** |

Reproduce:

```bash
bash rust/build.sh
python benchmarks/bench_sweep.py 200 4
python benchmarks/bench_tick_l2.py
python benchmarks/bench_options.py
cargo run --release --manifest-path rust/Cargo.toml --bin kolibri_rs -- bench
```

See [`docs/benchmarks.md`](https://github.com/666-Quant/kolibribt/blob/main/docs/benchmarks.md) for the full matrix and benchmark notes. Historical comparison figures from older revisions (for example vectorbt's `Portfolio.from_order_func` at ~720 ms per million bars per config) were measured on different workloads and are not re-run here.
