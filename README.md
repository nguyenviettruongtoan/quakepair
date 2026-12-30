# QuakePair

**Link two earthquake catalogues when a timestamp offset may change partway through.** QuakePair sums over partial one-to-one matches, discrete clock offsets and an optional change point. Every candidate gets a probability, including rivals for the same event. The audit also exposes unmatched events and uncertainty about the clock change.

![Generated example showing two offset distributions and competing matches](docs/audit.png)

## Reproduce the example

Tested with CPython 3.10 on Linux. From the repository root, use a fresh output path on each run.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m quakepair examples/west.csv examples/east.csv --out out/demo
python -m quakepair examples/west.csv examples/east.csv --reset-prior 0 --threshold .9 --out out/stable
```

The first run on the handcrafted example prints:

```text
6 accepted / 15 candidates
Clock means +5.900 to -6.667 s   P(redraw) 1.000
Peak states 6   arcs 54
out/demo/audit.png
```

In the example the posterior assigns nearly equal mass to breaks after c and d. Event d has no plausible counterpart. A single best breakpoint would hide this ambiguity.

Input is UTF-8 CSV with the header `id,time_s,lat,lon,mag`. Use a common epoch in seconds, decimal degrees and comparable magnitude scales. IDs must be unique within a file, 1–80 ASCII letters, digits, underscores, dots or hyphens, beginning with a letter, digit or underscore. The loader sorts by time. Equal-time events retain CSV order. Right minus left defines all signed differences.

| Output | Interpretation |
|---|---|
| pairs.csv | Every gated edge with time difference, km, magnitude difference, marginal probability and decision |
| events.csv | Probability of having no partner for each event on both sides |
| clock.csv | Separate initial and final offset distributions |
| breaks.csv | Unconditional probability of a redraw after each left event except the last |
| audit.png | Endpoint clocks and up to eight links nearest the threshold. Long IDs use physical row numbers in pairs.csv |

The threshold is strict, 0.5 by default, adjustable through 1. Each endpoint has at most one partner, so two incident edges cannot both exceed 0.5. Under equal costs per missed or extra edge this decision minimizes expected symmetric difference. It need not maximize F1.

## Inference

```text
time-sorted CSVs → time band → great-circle gate → pair scores on 25 offsets
                                                           ↓
CSV + review plot ← edge and clock marginals ← forward / reverse frontier DP
```

Candidates lie within 22 seconds and 15 km. At clock offset s, a link gets the log weight

```text
9 − ½ [ ((dt − s) / 2)² + (km / 3)² + (dm / 0.45)² ].
```

Each unmatched event contributes zero log weight. This is a conditional scoring model over matchings. Its probabilities depend on the chosen scales, prior and gates. The clock starts uniformly on integer seconds from −12 to 12. With probability p (default 0.25), draw it again uniformly after a uniformly chosen gap between consecutive left events. The same value can be drawn twice. With a single left event the clock is constant.

**Forward.** A state records the occupied right endpoints that can still appear in a future row, a clock and a flag indicating whether the redraw happened. Skip the current left event or take one unoccupied edge. Expire right endpoints after their last possible use, allowing crossing matches. Histories with the same state have identical continuations, so their weights add. At each gap, keep both channels and inject the unused channel's sum across clocks into every used-channel clock with factor p / [(1−p)(n−1)25]. Relative to the no-redraw branch this assigns every possible redraw path exactly its prior odds. No path can redraw twice.

**Reverse.** Start from normalized terminal weights. Send each state's posterior mass back to its incoming arcs in proportion to their forward contributions. The incoming fractions sum to one. Sum edge flows to obtain link marginals, and redraw flows to obtain gap probabilities. The implementation aggregates in log space. Enumeration tests cover 120 small graphs, including every legal matching and clock trajectory on a reduced grid.

For G clocks, A reachable assignment arcs and S stored frontier states, numeric work is O(GA) and storage O(GS + G times edge count), plus set operations. Width can grow exponentially with local crowding. The CLI stops at 10,000 events per side, two million temporal candidates, 100,000 edges or 200,000 forward arcs. A dense regional burst can exceed the budget. Separate windows lose links across their boundaries.

## Study

Run in the activated environment. The first three commands download hash-checked, commit-pinned [SCEDC Southern California Seismic Network snapshots](https://github.com/SCEDC/SCEDC-catalogs). Outputs go to `out/`. Source data stays under `data/`.

```sh
python -m study.run pilot
python -m study.run diagnostic
python -m study.run test
python -m study.summary
python -m study.report
```

**Question.** Can uncertainty over a single clock change restore linkage when the offset jumps, and what price do stable or sparse windows pay?

Each original pair compares early and later versions of one UTC day from **the same network**. Only eq rows enter. Equality of SCEDC event IDs supplies a proxy label after inference. The graph receives only time, coordinates and magnitude. Revisions can split or retire IDs. This experiment evaluates recovery of catalogue IDs. Transfer to independent networks remains open.

- **Pilot** on 2023-04-30 selected the common link bonus by mean per-case multiclass Brier loss for the constant model. The initial 2–5 sweep was extended to 9 as loss continued falling. The minimum tested was 9, at the boundary.
- **Diagnostic** on 2019-07-06 and 2020-04-04 exposed the failure of one constant clock on simulated sign flips (F1 0.6410). This motivated the optional redraw. We chose prior 0.25 before evaluating the next days.
- **Test** on 2019-07-07 and 2020-04-05 used fresh perturbation seeds and the same event sequences on adjacent days, so regional dependence is plausible. The split-vote comparator was added after seeing the adaptive result. The model parameters stayed fixed.

Each day contributes one unmodified case and three perturbations of each hour. For each nonempty hour, split both snapshots before perturbing. Draw a right offset from ±7 or ±10 s. Add independent Gaussian errors with standard deviations 2 s, 0.021° latitude, 0.026° longitude and 0.32 magnitude. **Shift** keeps the offset, **sparse** samples up to four left events and keeps each right event with probability 0.65, **reset** reverses the sign at minute 30 of the original right times. The solver sees neither the break nor the true offset. Synthetic perturbations are stress tests. There is no claim of a clock defect in SCEDC.

### Held-out micro F1

| Method | Original | Shift | Sparse | Reset |
|---|---:|---:|---:|---:|
| Greedy, zero clock | .9692 | .5771 | .5561 | .5623 |
| Global assignment, zero clock | .9692 | .5799 | .5561 | .5651 |
| Kernel vote + assignment | .9692 | **.9667** | .9771 | .6824 |
| Split vote + assignment | .9692 | .9645 | .9624 | .9631 |
| Joint, one clock | .9692 | .9661 | .9771 | .6884 |
| Joint, one clock without magnitude | **.9698** | .9637 | **.9810** | .6871 |
| Adaptive | .9692 | .9661 | .9624 | **.9649** |

Greedy takes descending positive scores. Global assignment maximizes summed positive scores with free skips via SciPy. Vote chooses the offset maximizing the sum of exponentiated scores. Split vote searches a free cut in left order with independent votes on each side, then solves one assignment. Additional ablations use the constant posterior clock mode with assignment (mode) or conditional marginals (plug), and relax right exclusivity during inference (independent). They share candidate gates and scales. These are in-repo comparisons.

The original pairings recovered 1,603 of 1,678 shared IDs, with 1,630 selected. The gates excluded 62 true links. Under reset, adaptive gained **27.65 percentage points** over one clock (95% paired hourly bootstrap 26.26 to 29.02) and **0.18 points** over split vote (0.00 to 0.52). On sparse inputs it lost 1.47 points to one clock. The main benefit over split voting is an explicit distribution over links and breaks. A clear F1 advantage over that comparator remains uncertain.

Brier loss includes every right class and unmatched, with out-of-gate truth assigned probability zero. We average per left event within each case, then equally across cases. Adaptive versus one clock scored .0779 versus .8544 under reset and .0885 versus .0572 under sparse (lower is better). Intervals resample paired hours 5,000 times within each scenario and condition on these two days. Adjacent hours may be correlated.

![Hourly posterior checks from the test run](docs/hours.png)

Adaptive gave redraw probability above 0.5 in 48/48 reset hours, 1/48 stable shifts and 3/48 sparse hours. The largest test frontier had seven states. Timing includes graph building and inference on a Linux VM, one pass per case. Rare jumps, small shifts, multiple changes, clock drift and location-dependent errors need separate validation.

![Terminal screenshot of the study report](docs/terminal.png)

[All test methods and intervals](results/summary.csv) · [Test cases](results/test.csv) · [Diagnostic](results/diagnostic.csv) · [Pilot](results/pilot.csv) · [Vietnamese research report](docs/study.docx)

## Related work

[USGS CatStat](https://github.com/usgs/CatStat/blob/master/initMkQCmulti.dat) configures time and distance tolerances. [Catalogue Toolkit](https://github.com/g-weatherill/catalogue_toolkit/blob/master/eqcat/isf_catalogue.py) includes event-key merging. [Long et al. (2018)](https://doi.org/10.6038/cjg2018L0593) describe joint temporal, spatial and magnitude comparisons and phase merging. QuakePair focuses on exact marginalization over competing one-to-one links and a possible clock redraw. Phase association and hypocenter relocation are outside its scope.

MIT for the code and synthetic example. NumPy supplies arrays, SciPy supplies softmax and the study assignment baseline, and Matplotlib renders the audit. SCEDC retains its catalogue terms. Snapshot revisions and digests are recorded in [the loader](study/data.py).
