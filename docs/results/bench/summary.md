Sampler trained on: apple, banana, bicycle, bird, car, cat, dog, orange. 'Seen' = images whose objects are all among these; 'unseen' = none of them. Exact accuracy in %, mean ± std over seeds.

### Counter: owlv2

| Benchmark | Row | Exact % | MAE | Bias | Over % | MAE n1–3 | n4–6 | n7–10 | n11–20 | Exact seen % | Exact unseen % | CLIP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cococount | prompt alone | 31.4 ± 2.5 | 2.29 | +1.83 | 52.5 | 0.63 | 1.28 | 5.02 | – | 39.0 (n=200) | 28.8 (n=600) | – |
| cococount | Method M | 36.6 ± 2.9 | 1.88 | +1.25 | 46.5 | 0.56 | 1.10 | 4.01 | – | 45.5 (n=200) | 33.7 (n=600) | – |
| d2d_large | prompt alone | 1.9 ± 0.2 | 11.30 | +5.97 | 58.9 | – | – | – | 11.30 | 0.9 (n=320) | 2.1 (n=1280) | – |
| d2d_large | Method M | 2.9 ± 1.4 | 9.43 | +3.63 | 56.1 | – | – | – | 9.43 | 1.9 (n=320) | 3.1 (n=1280) | – |
| d2d_multi | prompt alone | 2.4 ± 0.7 | 3.61 | +1.06 | 43.7 | 2.09 | 3.73 | 5.26 | – | 3.8 (n=52) | 2.5 (n=972) | – |
| d2d_multi | Method M | 2.4 ± 0.9 | 3.59 | +0.93 | 42.9 | 2.20 | 3.69 | 5.11 | – | 0.0 (n=52) | 2.5 (n=972) | – |
| d2d_small | prompt alone | 26.4 ± 2.8 | 3.65 | +2.73 | 51.7 | 0.86 | 2.58 | 6.55 | – | 31.6 (n=320) | 25.2 (n=1280) | – |
| d2d_small | Method M | 22.5 ± 1.1 | 3.34 | +2.16 | 51.7 | 1.02 | 2.32 | 5.85 | – | 25.6 (n=320) | 21.7 (n=1280) | – |

### Counter: yolo

| Benchmark | Row | Exact % | MAE | Bias | Over % | MAE n1–3 | n4–6 | n7–10 | n11–20 | Exact seen % | Exact unseen % | CLIP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cococount | prompt alone | 32.8 ± 1.8 | 1.90 | +1.10 | 48.4 | 0.61 | 1.31 | 3.80 | – | 39.5 (n=200) | 30.5 (n=600) | 32.64 |
| cococount | Method M | 36.8 ± 4.4 | 1.42 | +0.24 | 38.2 | 0.68 | 1.04 | 2.55 | – | 41.0 (n=200) | 35.3 (n=600) | 32.40 |
| d2d_large | prompt alone | 4.1 ± 0.8 | 6.82 | -0.86 | 38.9 | – | – | – | 6.82 | 6.2 (n=320) | 3.5 (n=1280) | 32.28 |
| d2d_large | Method M | 3.7 ± 1.0 | 6.76 | -2.96 | 31.1 | – | – | – | 6.76 | 5.9 (n=320) | 3.1 (n=1280) | 32.00 |
| d2d_multi | prompt alone | 3.1 ± 0.9 | 2.79 | -0.16 | 38.1 | 1.65 | 2.77 | 4.14 | – | 3.8 (n=52) | 2.7 (n=972) | 36.08 |
| d2d_multi | Method M | 2.7 ± 0.4 | 2.75 | -0.64 | 32.5 | 1.62 | 2.65 | 4.20 | – | 1.9 (n=52) | 2.6 (n=972) | 35.81 |
| d2d_small | prompt alone | 28.1 ± 4.5 | 2.58 | +1.45 | 46.9 | 0.76 | 2.02 | 4.36 | – | 32.2 (n=320) | 27.1 (n=1280) | 31.47 |
| d2d_small | Method M | 25.9 ± 2.1 | 2.23 | +0.59 | 42.5 | 0.76 | 1.82 | 3.65 | – | 23.1 (n=320) | 26.6 (n=1280) | 31.26 |

