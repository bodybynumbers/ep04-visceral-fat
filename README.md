# 12,000 CDC Body Scans: Does a Piece of String Beat BMI at Finding Visceral Fat?

**Channel:** [Body by Numbers](https://youtube.com/@BodyByNumbersLab)
**Episode:** *The Visceral Fat Test That Beats BMI: 12,000 CDC Scans*

The Python code and derived results behind the film. No raw CDC files are stored here.

**The test:** cut a string to your height and fold it in half. If it goes round your waist, your waist is under half your height. The film adds a second mark at six-tenths of your height. It's for adults, and not for use in pregnancy.

## Key findings

NHANES 2011–2018 body scans (DXA): 11,972 adults aged 20–59, 11,841 of them with waist and height measured. "High visceral fat" means the top quarter for your own sex. That is our yardstick, not a medical cut-off.

| Finding | Result (95% CI) |
|---|---|
| Correlation with visceral fat, waist-to-height minus BMI | men +0.101 (0.089–0.113), women +0.065 (0.054–0.077) |
| Same, with age held fixed | men +0.054 (0.045–0.064), women +0.049 (0.037–0.060) |
| Waist under half of height, and high visceral fat | 2 of 2,532 people |
| Adults flagged by waist over six-tenths of height / by BMI 30+ | 38% / 38% |
| People with high visceral fat caught by each | 85% / 80%, difference 5.7 points (4.2–7.2) |
| High visceral fat, by waist ÷ height: under 0.5 / 0.5–0.59 / 0.6+ | 0.1% / 9% / 56% |
| Adults whose waist is under half their height, 2021–23, ages 20–39 / 40–59 / 60+ | 30% / 13% / 7% |
| The same in 1999–2002 | 37% / 21% / 10% |

The six-tenths against BMI 30 comparison was added after we saw the first results, so treat it as exploratory. The 0.5 and 0.6 marks are the ones England's [NICE guidance](https://www.nice.org.uk/guidance/ng246) already uses.

### What shrinks it

Our own pooling of the trials in [Recchia 2023](https://doi.org/10.1136/bjsports-2022-106304), with one row per trial. Effects are standardised; below zero means visceral fat fell more than in the control group.

| | Trials | Pooled effect (95% CI) | Leaned the right way |
|---|---|---|---|
| Exercise | 26 | −0.29 (−0.41 to −0.18) | 25 of 26 |
| Eating less | 15 | −0.52 (−0.70 to −0.34) | 15 of 15 |
| Exercise minus eating less, same trial | 5 (136 people) | −0.26 (−0.60 to 0.09) | no clear winner |

The first two rows come from different trials, so they can't be read as a contest. Only the third row compares the two directly. We added it after seeing the data.

## Checked against published numbers

| Benchmark | Published | Ours |
|---|---|---|
| [Bennett 2023](https://doi.org/10.1002/oby.23888), visceral fat scans, all ages / 20–59 | 19,270 / 11,972 | 19,270 / 11,972 |
| [Xu 2022](https://doi.org/10.3390/ijerph191912103), visceral fat, ages 18–59, 2011–12 | 102.40 cm² | 102.40 cm² |
| Xu 2022, visceral fat, ages 18–59, 2017–18 | 99.64 cm² | 99.64 cm² |
| NCHS, mean waist 2015–18, men / women 20+ | 102.9 / 98.4 cm | 102.9 / 98.4 cm |
| Recchia 2023, exercise, rows pooled as plotted | −0.28 (−0.37 to −0.19) | −0.28 (−0.38 to −0.18) |
| Recchia 2023, eating less, rows pooled as plotted | −0.53 (−0.71 to −0.35) | −0.54 (−0.71 to −0.37) |

All 24 Xu means and 4 NCHS means we compared match. They are listed in `out/results.json` under `A_benchmarks`.

## Limits

- Scans cover ages 20–59 in 2011–2018 only. Each person was scanned once, so this can't show change over time or cause.
- DXA estimates visceral fat. It isn't a CT or MRI scan.
- The heaviest people often had no usable scan. We reweight for that, but it can't recover people over the scanner's limit.
- Part of the string's lead over BMI is age: waists and visceral fat both rise with age.
- Finding visceral fat better is not the same as predicting illness better. In [one large study](https://doi.org/10.1371/journal.pone.0157703) the two predicted diabetes about equally well.
- Survey response was lower in 2021–23.
- The trials cover adults with overweight or obesity.

## How to reproduce

1. Download the 26 public `.xpt` files listed in `filelist.txt` from [CDC NHANES](https://wwwn.cdc.gov/nchs/nhanes/) into `raw_xpt/`.
2. Python 3.10+ with `pandas`, `numpy` (2.0 or newer) and `scipy`.
3. Run:
   ```bash
   python3 -I visceral_fat_analysis.py out raw_xpt
   python3 -I two_men.py out raw_xpt
   python3 -I lineup.py out raw_xpt
   python3 -I pool_trials.py data/trial_effects_recchia2023.csv out
   ```

| File | What it gives | Output |
|---|---|---|
| `visceral_fat_analysis.py` | Benchmarks, string against BMI, pass rates by age | `out/results.json` |
| `two_men.py` | The film's two men: same BMI, least and most visceral fat | `out/two_men.json` |
| `lineup.py` | The line-up chart of everyone scanned | `out/lineup.json` |
| `pool_trials.py` | The exercise and eating-less trials | `out/forest.json` |
| `data/trial_effects_recchia2023.csv` | The 62 effects read from Figures 1 and 3 of Recchia 2023 | |

## License and disclaimer

Code: MIT. NHANES data are US government public data. The trial effects are figures reported in Recchia 2023; please cite that paper if you use them. Educational population data only, not individual medical advice.
