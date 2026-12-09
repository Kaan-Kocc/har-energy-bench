# har-energy-bench

**Experimental time, memory, energy and performance complexity of classical ML classifiers**
Course project for CSE303 / BYM303 / MEK351 *Algorithm Analysis* (2026–2027), Topic 1 – Machine Learning models.
Author: Kaan Koç

Six classifiers (Logistic Regression, k-Nearest Neighbors, SVM with RBF kernel, Decision Tree,
Random Forest, Histogram Gradient Boosting) are trained and evaluated on the same task: recognising
six daily activities from smartphone accelerometer/gyroscope features (UCI HAR,
[OpenML 1478](https://www.openml.org/d/1478), [Kaggle](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones)).
For **training and inference separately** the benchmark measures:

| Dimension | Quantity | How |
|---|---|---|
| Time | wall time, CPU time, utilisation `u = CPU/wall` | `time.perf_counter`, `psutil` |
| Space | peak RAM increase during the call, model size | Linux kernel high-water mark (`VmHWM`, reset via `/proc/self/clear_refs`), 1 ms RSS sampling on other OSes; pickled model bytes |
| Energy | CPU + RAM energy (J), CO2e (mg) | CodeCarbon `OfflineEmissionsTracker`, process mode, Turkish grid |
| Performance | accuracy, macro precision/recall/F1, macro OvR ROC-AUC | scikit-learn |

Operations shorter than 1 s are repeated inside one energy window until it lasts ≥ 1 s, then divided by
the number of calls (batch protocol). Every block runs in a fresh Python process; models run in a random
order after an untimed warm-up.

## Experiments

* **E1 – full data**: n = 7,352 training windows, 10 repetitions for each thread setting
  (1 thread = primary, all cores = library defaults), interleaved with alternating order.
* **E2 – scaling**: n ∈ {460, 650, 919, 1300, 1838, 2599, 3676, 5199} (ratio √2), 5 repetitions, 1 thread.
  Together with E1 this gives 9 sizes over a 16× range; growth exponents b (T ∝ n^b) are fitted on log–log axes.

Statistics: mean ± SD, Friedman + pairwise Wilcoxon signed-rank with Holm correction (α = 0.05),
95 % confidence intervals for the exponents.

## How to run

Requires Python ≥ 3.10.

```bash
pip install -r requirements.txt

python run_experiments.py --quick     # 5-minute smoke test -> results/raw_quick
python run_experiments.py             # full protocol (~50 min on 2 vCPUs) -> results/raw
python analyze_results.py             # tables, statistics, figures -> results/{summary,stats,tables,figures}

cd paper
python sync_assets.py                 # copy figures/tables into the paper folder
latexmk -pdf main.tex                 # or upload the paper/ folder to Overleaf
```

The data set is downloaded automatically (UCI repository, with a GitHub mirror as fallback) and its
parsed arrays are checked against a SHA-256 fingerprint. You can also put the extracted
`UCI HAR Dataset` folder into `data/` or pass `--data-dir`.

Interrupted runs can be restarted: blocks already present in `results/raw/*.jsonl` are skipped.

## Repository layout

```
aibench/            benchmark package
  config.py         experiment grid (sizes, repetitions, thread settings, batch window)
  data.py           download / parse / cache / verify UCI HAR
  models.py         the six models + model size and structure
  measure.py        time, CPU time, peak RAM, CodeCarbon energy, batch protocol
  metrics.py        accuracy, precision, recall, F1, ROC-AUC
  worker.py         runs one block in a fresh process, appends JSON lines
  sysinfo.py        hardware / software description
run_experiments.py  orchestrates all blocks
analyze_results.py  summaries, Friedman/Wilcoxon-Holm, exponents, figures, LaTeX tables
results/            raw measurements (JSONL) and everything derived from them
paper/              IEEE conference paper (LaTeX) that \input's the generated tables
```

## Notes on energy measurement

* With readable Intel RAPL counters (Linux, often `sudo chmod -R a+r /sys/class/powercap/intel-rapl`)
  CodeCarbon measures CPU energy from hardware counters. Without them (virtual machines, most laptops
  without root) it estimates CPU power from the process CPU time and a TDP value, and adds a RAM power
  term. The paper explains what this means for the interpretation of the energy results.
* The machine used for the reported results is described in `results/system.json` (2-vCPU Intel Xeon
  KVM virtual machine, Ubuntu 24.04, Python 3.13, scikit-learn 1.9.1, CodeCarbon 3.3.3).
* **If you re-run the experiments on another computer**, all tables, figures and numbers in the paper
  are regenerated automatically, but the hardware is different: re-read the discussion in Section V,
  because qualitative statements were written for the original run.

## License

Code: MIT. UCI HAR data set: CC BY 4.0, please cite Anguita et al., ESANN 2013.
