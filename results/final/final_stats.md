## Qwen2.5-0.5B, 20M stage-1 tokens, 3 seeds (mean ± sd)
| Method | headline | sentiment | xnli | qa |
|---|---|---|---|---|
| LoRA | 89.0 ± 0.9 | 67.8 ± 0.7 | 54.3 ± 0.8 | 28.8 ± 1.9 |
| LoRA+CPT | 89.8 ± 1.1 | 72.8 ± 1.3 | 56.5 ± 0.9 | 33.7 ± 1.5 |
| VX-mean | 91.0 ± 1.3 | 78.8 ± 5.5 | 50.5 ± 0.8 | 37.2 ± 2.5 |
| MAVERIC | 90.6 ± 0.3 | 79.1 ± 2.6 | 49.5 ± 0.5 | 35.9 ± 0.2 |

## Paired bootstrap (items pooled over 3 seeds), Holm over 16 tests
| A − B | task | Δ | 95% CI | p_Holm |
|---|---|---|---|---|
| MAVERIC − LoRA+CPT | headline | +0.8 | [-0.4, +2.1] | 0.694 |
| MAVERIC − LoRA+CPT | sentiment | +6.3 | [+4.4, +8.2] | 0 |
| MAVERIC − LoRA+CPT | xnli | -6.9 | [-7.8, -6.0] | 0 |
| MAVERIC − LoRA+CPT | qa | +2.1 | [-0.3, +4.5] | 0.435 |
| VX-mean − LoRA+CPT | headline | +1.3 | [+0.1, +2.5] | 0.27 |
| VX-mean − LoRA+CPT | sentiment | +6.0 | [+4.1, +8.0] | 0 |
| VX-mean − LoRA+CPT | xnli | -6.0 | [-6.9, -5.1] | 0 |
| VX-mean − LoRA+CPT | qa | +3.5 | [+1.0, +5.9] | 0.0522 |
| MAVERIC − VX-mean | headline | -0.5 | [-1.4, +0.5] | 0.694 |
| MAVERIC − VX-mean | sentiment | +0.3 | [-1.4, +1.9] | 0.765 |
| MAVERIC − VX-mean | xnli | -0.9 | [-1.7, -0.2] | 0.123 |
| MAVERIC − VX-mean | qa | -1.4 | [-3.3, +0.6] | 0.694 |
| MAVERIC − LoRA | headline | +1.6 | [+0.3, +2.9] | 0.15 |
| MAVERIC − LoRA | sentiment | +11.3 | [+9.4, +13.3] | 0 |
| MAVERIC − LoRA | xnli | -4.7 | [-5.6, -3.8] | 0 |
| MAVERIC − LoRA | qa | +7.0 | [+4.6, +9.5] | 0 |

## qwen15_s13
| Method | headline | sentiment | xnli | qa |
|---|---|---|---|---|
| zero-shot | 10.0 | 49.3 | 33.4 | 15.0 |
| LoRA | 90.0 | 81.9 | 60.8 | 50.6 |
| LoRA+CPT (5M) | 91.5 | 71.3 | 61.7 | 52.4 |
| LoRA+CPT (20M) | 91.5 | 80.7 | 62.7 | 52.0 |
| VX-random (5M) | 90.4 | 61.2 | 49.1 | 37.2 |
| VX-mean (5M) | 90.7 | 72.4 | 50.0 | 36.4 |
| MAVERIC (5M) | 91.4 | 63.8 | 48.9 | 33.1 |
| VX-mean (20M) | 91.4 | 86.1 | 55.0 | 44.4 |
| MAVERIC (20M) | 90.6 | 76.8 | 54.7 | 42.8 |

## qwen05_5M_s13
| Method | headline | sentiment | xnli | qa |
|---|---|---|---|---|
| zero-shot | 0.2 | 49.2 | 33.3 | 2.5 |
| LoRA | 88.5 | 68.2 | 53.8 | 29.7 |
| LoRA+CPT | 89.1 | 73.1 | 57.4 | 30.9 |
| VX-random | 88.2 | 64.7 | 48.9 | 31.6 |
| VX-mean | 90.3 | 69.9 | 47.4 | 31.7 |
| MAVERIC | 89.2 | 73.7 | 46.8 | 25.6 |

## ablation_5M_s13
| Method | headline | sentiment | xnli | qa |
|---|---|---|---|---|
| MAVERIC (full) | 89.2 | 73.7 | 46.8 | 25.6 |
| no CSAI (alpha=1) | 90.4 | 67.1 | 47.2 | 29.6 |
| no anchor (beta=0) | 88.5 | 62.9 | 47.4 | 27.3 |
| no freq. weights (gamma=0) | 89.4 | 67.0 | 48.4 | 28.3 |
| VX-mean | 90.3 | 69.9 | 47.4 | 31.7 |

## Efficiency (seed 13)
| run|task | in-tok | prefill ms | dec tok/s | train h | kWh |
|---|---|---|---|---|---|
| LoRA|xnli | 273 | 32 | 34.7 | 0.61 | 0.040 |
| LoRA|qa | 1316 | 77 | 40.5 | 0.66 | 0.044 |
| LoRA+CPT 20M|xnli | 273 | 28 | 39.9 | 2.83 | 0.187 |
| LoRA+CPT 20M|qa | 1316 | 80 | 39.9 | 2.91 | 0.192 |
| VX-mean 20M|xnli | 124 | 27 | 40.2 | 2.52 | 0.160 |
| VX-mean 20M|qa | 501 | 31 | 40.2 | 2.49 | 0.168 |
| MAVERIC 20M|xnli | 124 | 29 | 38.1 | 2.44 | 0.165 |
| MAVERIC 20M|qa | 501 | 31 | 40.5 | 2.43 | 0.162 |
| 1.5B LoRA|xnli | 273 | 49 | 34.1 | 1.35 | 0.090 |
| 1.5B LoRA|qa | 1316 | 272 | 34.9 | 1.54 | 0.103 |
| 1.5B LoRA+CPT 20M|xnli | 273 | 53 | 28.0 | 6.86 | 0.452 |
| 1.5B LoRA+CPT 20M|qa | 1316 | 258 | 28.9 | 6.85 | 0.451 |
| 1.5B MAVERIC 20M|xnli | 124 | 34 | 32.7 | 6.10 | 0.410 |
| 1.5B MAVERIC 20M|qa | 501 | 95 | 33.5 | 5.98 | 0.401 |