<div align="center">

# Beyond Accuracy

### Time, Memory, Energy and Performance Complexity of Classical ML Classifiers

*An experimental algorithm-analysis study on smartphone-sensor human activity recognition*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![CodeCarbon](https://img.shields.io/badge/energy-CodeCarbon-2E8B57)
![Paper](https://img.shields.io/badge/paper-IEEE%20format-00629B?logo=ieee&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Kaan Koç · Ayça Arımum**
Department of Mechatronics Engineering, Istanbul Health and Technology University
*Algorithm Analysis (MEK351), 2026–2027 · Topic 1: Machine Learning models*

[Paper (PDF)](paper/main.pdf) · [Results](results/) · [How to run](#how-to-run)

</div>

---

## Overview

Machine-learning models are usually compared by **accuracy alone**. Every training run and every
prediction also costs **time**, **memory** and **energy**. This project measures all four dimensions
for six classical classifiers trained on the same task. It then compares the measured growth rates
with the **theoretical complexity** of each algorithm.

| Item | Details |
|---|---|
| **Task** | Recognise 6 daily activities from smartphone accelerometer and gyroscope features |
| **Dataset** | UCI HAR ([OpenML 1478](https://www.openml.org/d/1478), [Kaggle](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones)): 7,352 training and 2,947 test windows, 561 features, test subjects unseen in training |
| **Models** | Logistic Regression · k-Nearest Neighbors · SVM (RBF) · Decision Tree · Random Forest · Hist. Gradient Boosting |
| **Measured** | Separately for **training** and **inference**: wall/CPU time, peak RAM, model size, energy (J) and CO₂e, accuracy/precision/recall/F1/ROC-AUC |
| **Protocol** | 10 paired repetitions on the full data (1 thread and all cores) and 9 training-set sizes over a 16× range; 360 model runs in total |

## Key findings

| Model | Macro F1 | Train time | Train energy | Inference latency | Inference energy | Model size |
|---|:-:|--:|--:|--:|--:|--:|
| **Logistic Regression** | **0.955** | 1.37 s | 19.1 J | 0.90 µs | 12.6 µJ | 0.03 MB |
| SVM (RBF) | 0.951 | 1.78 s | 24.9 J | 767 µs | 10,689 µJ | 10.1 MB |
| Hist. Gradient Boosting | 0.931 | 27.1 s | 378 J | 44.9 µs | 622 µJ | 2.6 MB |
| Random Forest | 0.925 | 9.98 s | 139 J | 13.4 µs | 184 µJ | 5.7 MB |
| k-Nearest Neighbors | 0.877 | 0.002 s | 0.03 J | 286 µs | 3,989 µJ | 31.5 MB |
| Decision Tree | 0.857 | 4.18 s | 58.2 J | 0.54 µs | 7.6 µJ | 0.04 MB |

<sub>Full training set (n = 7,352), single thread, mean of 10 repetitions. Inference values are per test window.</sub>

- **Theory matches measurement once implementation details are included.** SVM training grows as
  *n*<sup>1.55</sup>, below the textbook *n*², because its support vectors grow only as *n*<sup>0.61</sup>.
  KNN inference grows linearly (*n*<sup>1.11</sup>). Logistic-regression and tree inference stay nearly constant.
- **Energy = average power × time.** On one core, energy complexity equals time complexity.
- **More threads are not always greener.** Using all cores saved **36 %** of Random Forest training energy,
  but made Logistic Regression training **3.7× more energy-hungry**, because multithreaded linear algebra slowed it down.
- **The simplest model wins on this task.** Logistic Regression is the most accurate model and is Pareto-optimal.
  The almost equally accurate SVM needs **847× more energy per prediction**.

## Figures

<p align="center">
  <img src="results/figures/fig_scaling.png" width="95%" alt="Scaling of time, memory, energy and F1 with training-set size"><br>
  <em>Time, space, energy and accuracy versus training-set size (log–log)</em>
</p>

<p align="center">
  <img src="results/figures/fig_tradeoff.png" width="95%" alt="Accuracy versus cost, Pareto front"><br>
  <em>Performance–cost trade-off: models in bold are Pareto-optimal</em>
</p>

<p align="center">
  <img src="results/figures/fig_energy_time.png" width="95%" alt="Energy versus time and power versus CPU utilisation"><br>
  <em>Energy follows E = P̄·T, with average power set by CPU utilisation</em>
</p>

<table>
  <tr>
    <td width="50%"><img src="results/figures/fig_profile.png" alt="Rank profile"><br><em>Rank of each model per criterion</em></td>
    <td width="50%"><img src="results/figures/fig_threads.png" alt="One thread vs all cores"><br><em>All cores vs. one thread: speed-up and energy ratio</em></td>
  </tr>
</table>

## How it is measured

| Dimension | Quantity | Method |
|---|---|---|
| Time | wall time, CPU time, utilisation `u = CPU / wall` | `time.perf_counter`, `psutil` |
| Space | peak RAM increase during the call, model size | Linux kernel high-water mark (`VmHWM`, reset before each call); 1 ms RSS sampling on other OSes; pickled model bytes |
| Energy | CPU + RAM energy (J), CO₂e (mg) | CodeCarbon `OfflineEmissionsTracker` (process mode, Turkish grid intensity) |
| Performance | accuracy, macro precision/recall/F1, OvR ROC-AUC | scikit-learn |

- Operations shorter than 1 s are repeated inside one energy window and then divided by the number of calls.
- Every experimental block runs in a fresh Python process with an untimed warm-up.
- The six models run in a random order within each block.
- Statistics: mean ± SD, Friedman test, Wilcoxon signed-rank tests with Holm correction, and log–log growth exponents with 95 % confidence intervals.

## How to run

```bash
pip install -r requirements.txt

python run_experiments.py --quick   # 5-minute smoke test
python run_experiments.py           # full protocol (~50 min on 2 cores)
python analyze_results.py           # tables, statistics and figures

cd paper
python sync_assets.py               # copy figures and tables into the paper
latexmk -pdf main.tex               # or upload the paper/ folder to Overleaf
```

The dataset is downloaded automatically and verified with a SHA-256 fingerprint.
Interrupted runs can be restarted, because finished blocks are skipped.

> **Note:** If you re-run the experiments on another computer, all tables, figures and numbers
> are regenerated. The hardware will differ, so re-read the discussion section of the paper.

## Repository structure

```
aibench/              benchmark package
├── config.py         experiment grid (sizes, repetitions, thread settings)
├── data.py           download, parse, cache and verify UCI HAR
├── models.py         the six models, model size and structure
├── measure.py        time, CPU time, peak RAM, CodeCarbon energy
├── metrics.py        accuracy, precision, recall, F1, ROC-AUC
├── worker.py         runs one experimental block in a fresh process
└── sysinfo.py        hardware and software description
run_experiments.py    runs all experiments
analyze_results.py    statistics, growth exponents, figures, LaTeX tables
results/              raw measurements (JSONL) and everything derived from them
paper/                IEEE conference paper (LaTeX source + PDF)
```

## Experimental environment

Intel Xeon @ 2.1 GHz (2 vCPU, KVM virtual machine), 7.8 GB RAM, no GPU, Ubuntu 24.04, Python 3.13,
scikit-learn 1.9.1, CodeCarbon 3.3.3. Intel RAPL counters were not available, so energy is estimated
from CPU utilisation. The paper explains how this affects the interpretation.

## License

Code: [MIT](LICENSE). UCI HAR dataset: CC BY 4.0 (Anguita et al., ESANN 2013).
