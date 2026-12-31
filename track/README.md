# llm-sampling-study/track

Can a stochastic search that follows the attention from token to token replace scoring every key?
llm-sampling-study REQ-0007, REQ-0008. Run `../run_track.sh` (about 45 minutes, 1.4 GB in `rec/`).

Qwen2.5-1.5B-Instruct, 16 conversations of 5100 to 7400 tokens, up to 60 reply tokens each, F16 keys, exact replies fed back.
Novelty on all 28 layers, methods on every 4th. The first 4 and last 32 keys are always scored and left out of the results.
"Needles" are keys with at least 5% of a head's attention. "Bytes" are relative to reading the keys once per query head;
exact attention that reads them once for the 6 heads sharing them needs only 16.7% on this scale.

- Attention does move slowly: the search is right about that.
- At a 6% budget of multiply-adds the best search beats elimination on both sets. At 12% and 25% elimination wins on both.
- The search tests scattered keys. For the bytes it reads at 6% (14%), elimination at 12% finds more.
- Cold search is hardly better than random choice.

Not tested: speed, the effect of missed keys on replies, replies longer than 60 tokens, other models.


## long

| Looking near the important keys of | Keys covered | Attention missed | Needles missed |
|---|---|---|---|
| 1 back, +-0 | 0.5% | 19.1% | 4523/54595 = 8.3% |
| 1 back, +-1 | 1.0% | 13.1% | 2472/54595 = 4.5% |
| 1 back, +-4 | 1.9% | 9.7% | 1669/54595 = 3.1% |
| 8 back, +-0 | 1.4% | 8.0% | 2008/54595 = 3.7% |
| 8 back, +-1 | 2.7% | 4.7% | 833/54595 = 1.5% |
| 8 back, +-4 | 5.4% | 3.1% | 434/54595 = 0.8% |

| Method | Budget | Multiply-adds | Bytes | Attention found | Needles found | Keys in the fact found |
|---|---|---|---|---|---|---|
| oracle | 6% | 6.0% | 6.0% | 88.1% | 100.0% | 100.0% |
| oracle | 12% | 12.0% | 12.0% | 93.1% | 100.0% | 100.0% |
| oracle | 25% | 25.0% | 25.0% | 97.1% | 100.0% | 100.0% |
| eliminate | 6% | 6.0% | 6.0% | 60.3% | 88.5% | 90.4% |
| eliminate | 12% | 12.0% | 12.0% | 80.6% | 99.5% | 99.8% |
| eliminate | 25% | 25.0% | 25.0% | 91.3% | 100.0% | 100.0% |
| random | 6% | 6.0% | 6.0% | 5.5% | 5.8% | 5.6% |
| random | 12% | 12.0% | 12.0% | 11.4% | 11.4% | 11.3% |
| random | 25% | 25.0% | 25.0% | 24.4% | 24.7% | 24.4% |
| follow | 6% | 5.9% | 5.9% | 58.5% | 88.6% | 86.0% |
| follow | 12% | 11.4% | 11.4% | 71.9% | 95.4% | 96.8% |
| follow | 25% | 22.4% | 22.4% | 82.7% | 98.3% | 99.4% |
| cold | 6% | 5.1% | 17.1% | 6.6% | 6.9% | 6.9% |
| cold | 12% | 9.9% | 34.9% | 13.7% | 15.1% | 14.4% |
| cold | 25% | 20.3% | 71.5% | 26.9% | 28.8% | 27.9% |
| warm | 6% | 5.0% | 16.8% | 46.7% | 69.0% | 59.4% |
| warm | 12% | 9.9% | 34.5% | 60.6% | 82.2% | 78.8% |
| warm | 25% | 20.3% | 71.8% | 74.7% | 92.5% | 92.7% |
| warm+near | 6% | 5.0% | 16.9% | 63.5% | 92.5% | 93.4% |
| warm+near | 12% | 10.0% | 35.1% | 72.9% | 96.5% | 97.9% |
| warm+near | 25% | 20.5% | 73.4% | 82.0% | 98.5% | 99.3% |
| warm+near+heads | 6% | 4.7% | 14.1% | 67.0% | 95.7% | 97.2% |
| warm+near+heads | 12% | 9.1% | 28.2% | 74.6% | 97.7% | 98.9% |
| warm+near+heads | 25% | 18.5% | 57.2% | 82.7% | 99.0% | 99.7% |

## longb

| Looking near the important keys of | Keys covered | Attention missed | Needles missed |
|---|---|---|---|
| 1 back, +-0 | 0.4% | 16.6% | 4583/65416 = 7.0% |
| 1 back, +-1 | 0.8% | 11.3% | 2623/65416 = 4.0% |
| 1 back, +-4 | 1.6% | 8.1% | 1722/65416 = 2.6% |
| 8 back, +-0 | 1.2% | 6.6% | 1968/65416 = 3.0% |
| 8 back, +-1 | 2.3% | 4.0% | 851/65416 = 1.3% |
| 8 back, +-4 | 4.5% | 2.6% | 426/65416 = 0.7% |

| Method | Budget | Multiply-adds | Bytes | Attention found | Needles found | Keys in the fact found |
|---|---|---|---|---|---|---|
| oracle | 6% | 6.0% | 6.0% | 89.5% | 100.0% | 100.0% |
| oracle | 12% | 12.0% | 12.0% | 94.0% | 100.0% | 100.0% |
| oracle | 25% | 25.0% | 25.0% | 97.4% | 100.0% | 100.0% |
| eliminate | 6% | 6.0% | 6.0% | 62.5% | 89.3% | 93.3% |
| eliminate | 12% | 12.0% | 12.0% | 82.7% | 99.5% | 99.8% |
| eliminate | 25% | 25.0% | 25.0% | 92.3% | 100.0% | 100.0% |
| random | 6% | 6.0% | 6.0% | 5.3% | 5.2% | 5.3% |
| random | 12% | 12.0% | 12.0% | 11.5% | 11.6% | 11.4% |
| random | 25% | 25.0% | 25.0% | 24.7% | 24.7% | 24.1% |
| follow | 6% | 5.9% | 5.9% | 63.8% | 92.3% | 85.2% |
| follow | 12% | 11.4% | 11.4% | 75.9% | 96.7% | 97.2% |
| follow | 25% | 22.4% | 22.4% | 85.0% | 98.4% | 99.2% |
| cold | 6% | 5.1% | 17.1% | 6.7% | 7.3% | 6.6% |
| cold | 12% | 9.9% | 34.9% | 13.9% | 14.7% | 14.0% |
| cold | 25% | 20.3% | 71.6% | 27.4% | 29.2% | 27.8% |
| warm | 6% | 5.0% | 16.8% | 52.8% | 76.1% | 58.1% |
| warm | 12% | 9.9% | 34.6% | 64.6% | 85.7% | 78.5% |
| warm | 25% | 20.3% | 71.9% | 77.4% | 93.6% | 92.5% |
| warm+near | 6% | 5.0% | 16.7% | 68.1% | 94.7% | 93.1% |
| warm+near | 12% | 9.9% | 34.8% | 76.3% | 97.1% | 97.5% |
| warm+near | 25% | 20.4% | 73.0% | 84.2% | 98.6% | 99.1% |
| warm+near+heads | 6% | 4.6% | 13.9% | 71.3% | 97.0% | 96.8% |
| warm+near+heads | 12% | 9.0% | 27.8% | 77.9% | 98.2% | 98.8% |
| warm+near+heads | 25% | 18.4% | 56.5% | 84.9% | 99.1% | 99.4% |

## all

| Looking near the important keys of | Keys covered | Attention missed | Needles missed |
|---|---|---|---|
| 1 back, +-0 | 0.4% | 17.8% | 9106/120011 = 7.6% |
| 1 back, +-1 | 0.9% | 12.1% | 5095/120011 = 4.2% |
| 1 back, +-4 | 1.8% | 8.8% | 3391/120011 = 2.8% |
| 8 back, +-0 | 1.3% | 7.3% | 3976/120011 = 3.3% |
| 8 back, +-1 | 2.5% | 4.3% | 1684/120011 = 1.4% |
| 8 back, +-4 | 4.9% | 2.8% | 860/120011 = 0.7% |

| Method | Budget | Multiply-adds | Bytes | Attention found | Needles found | Keys in the fact found |
|---|---|---|---|---|---|---|
| oracle | 6% | 6.0% | 6.0% | 88.9% | 100.0% | 100.0% |
| oracle | 12% | 12.0% | 12.0% | 93.6% | 100.0% | 100.0% |
| oracle | 25% | 25.0% | 25.0% | 97.3% | 100.0% | 100.0% |
| eliminate | 6% | 6.0% | 6.0% | 61.5% | 88.9% | 91.6% |
| eliminate | 12% | 12.0% | 12.0% | 81.7% | 99.5% | 99.8% |
| eliminate | 25% | 25.0% | 25.0% | 91.8% | 100.0% | 100.0% |
| random | 6% | 6.0% | 6.0% | 5.4% | 5.5% | 5.5% |
| random | 12% | 12.0% | 12.0% | 11.5% | 11.5% | 11.3% |
| random | 25% | 25.0% | 25.0% | 24.6% | 24.7% | 24.3% |
| follow | 6% | 5.9% | 5.9% | 61.2% | 90.6% | 85.7% |
| follow | 12% | 11.4% | 11.4% | 74.0% | 96.1% | 96.9% |
| follow | 25% | 22.4% | 22.4% | 83.9% | 98.3% | 99.3% |
| cold | 6% | 5.1% | 17.1% | 6.6% | 7.1% | 6.8% |
| cold | 12% | 9.9% | 34.9% | 13.8% | 14.9% | 14.2% |
| cold | 25% | 20.3% | 71.6% | 27.1% | 29.0% | 27.9% |
| warm | 6% | 5.0% | 16.8% | 49.9% | 72.8% | 58.9% |
| warm | 12% | 9.9% | 34.6% | 62.7% | 84.1% | 78.6% |
| warm | 25% | 20.3% | 71.8% | 76.1% | 93.1% | 92.6% |
| warm+near | 6% | 5.0% | 16.8% | 65.9% | 93.7% | 93.3% |
| warm+near | 12% | 9.9% | 34.9% | 74.6% | 96.8% | 97.8% |
| warm+near | 25% | 20.5% | 73.2% | 83.2% | 98.6% | 99.3% |
| warm+near+heads | 6% | 4.7% | 14.0% | 69.2% | 96.4% | 97.0% |
| warm+near+heads | 12% | 9.1% | 28.0% | 76.3% | 97.9% | 98.8% |
| warm+near+heads | 25% | 18.4% | 56.8% | 83.9% | 99.0% | 99.6% |
