# 🦠 COVID-19 Global Data Analysis

**Week 3 — Project 3 | Syntecxhub Data Science Internship**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-orange?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12%2B-4C72B0?style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-1.10%2B-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)

---

## 📌 Overview

A comprehensive end-to-end **COVID-19 pandemic data analysis** across 6 countries from January 2020 to June 2022. This project processes country-wise timeseries data, applies rolling averages to smooth noise, automatically detects pandemic waves and peaks, and exports professional charts with written conclusions.

> **"Without data, you're just another person with an opinion."** — W. Edwards Deming

---

## 🌍 Countries Analysed

| 🇮🇳 India | 🇺🇸 USA | 🇧🇷 Brazil | 🇬🇧 UK | 🇩🇪 Germany | 🇿🇦 South Africa |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1.38B pop | 331M pop | 213M pop | 67M pop | 83M pop | 60M pop |

---

## 🎯 Project Objectives

```
✅  Load country-wise COVID timeseries & compute daily / weekly cases
✅  Plot country comparisons with rolling averages to smooth noise
✅  Detect peaks and compute basic reproduction insight (Rt proxy)
✅  Export 7 professional charts + Excel report + written conclusions
```

---

## 📁 Project Structure

```
Week3_Project3_COVID19_Analysis/
│
├── 📄 week3_project3_covid19_analysis.py    ← Main Python script
├── 📊 covid_timeseries.csv                  ← Input dataset (5,346 rows)
├── 📈 02_country_comparison_rolling_avg.png ← All-country comparison chart
├── 🔍 04_peak_detection.png                 ← Wave peak detection chart
├── 📋 covid_analysis_report.xlsx            ← 5-sheet Excel report
└── 📝 README.md                             ← This file
│
└── covid_output/   (auto-generated on run)
    ├── 01_daily_cases_per_country.png
    ├── 02_country_comparison_rolling_avg.png
    ├── 03_cumulative_cases_comparison.png
    ├── 04_peak_detection.png
    ├── 05_weekly_heatmap.png
    ├── 06_death_rate_comparison.png
    ├── 07_india_deep_dive.png
    └── conclusions_report.txt
```

---

## 📊 Dataset Description

| Feature | Description | Type |
|---|---|---|
| `Date` | Daily date from Jan 2020 to Jun 2022 | datetime |
| `Country` | One of 6 countries | string |
| `Confirmed` | Cumulative confirmed cases | int |
| `Deaths` | Cumulative deaths | int |
| `Recovered` | Cumulative recoveries | int |
| `Daily_Cases` | New cases reported that day | int |
| `Population_M` | Country population in millions | int |
| `Active` | Currently active cases | int |
| `Cases_Per_Million` | Normalised case count | float |

> **5,346 rows × 9 columns** covering 891 days × 6 countries

---

## 📈 Visualizations Generated

### 🗺️ Chart 1 — Daily Cases Per Country
Individual subplots for all 6 countries showing raw daily cases (shaded area) overlaid with the 7-day rolling average line, with auto-annotated peak values and dates.

### 🌐 Chart 2 — Multi-Country Rolling Average Comparison ⭐
All 6 countries on a single timeline with vertical wave markers (Wave 1 / Wave 2 / Wave 3). The clearest view of how each country's pandemic trajectory compared.

### 📉 Chart 3 — Cumulative Cases (Absolute + Per Million)
Side-by-side comparison of total confirmed cases vs. cases per million — revealing that smaller countries with high testing had higher per-capita rates.

### 🔍 Chart 4 — Peak Detection ⭐
Automated peak detection using `scipy.signal.find_peaks` with minimum prominence thresholds. Top 3 wave peaks annotated per country with exact values.

### 🗓️ Chart 5 — Weekly Cases Heatmap
Calendar-style heatmap showing weekly case intensity per country over time — colour intensity reveals wave timing at a glance.

### ⚰️ Chart 6 — Mortality & Reproduction Insight
Three-panel bar chart comparing Case Fatality Rate (%), Cases Per Million, and Peak Daily Cases across all countries.

### 🇮🇳 Chart 7 — India Deep Dive
Four-panel analysis of India: daily cases + rolling averages, cumulative confirmed/deaths/recovered, weekly bar chart, and active cases over time.

---

## 🔬 Key Findings

### 🌊 Wave Analysis

| Wave | Period | Key Event |
|---|---|---|
| **Wave 1** | Apr–Jun 2020 | Initial global outbreak, all countries impacted |
| **Wave 2** | Dec 2020–May 2021 | India's devastating Delta wave (~400K/day peak) |
| **Wave 3** | Jan 2022 | Omicron — USA hits record 800K/day but lower deaths |

### 📊 Country Comparison

| Country | Peak Daily Cases | Total Confirmed | Death Rate |
|---|---|---|---|
| 🇺🇸 USA | ~800K (Jan 2022) | ~120 Million | ~1.5% |
| 🇮🇳 India | ~530K (May 2021) | ~84 Million | ~1.5% |
| 🇧🇷 Brazil | ~237K (Jan 2022) | ~33 Million | ~1.5% |
| 🇬🇧 UK | ~272K (Dec 2021) | ~29 Million | ~1.5% |
| 🇩🇪 Germany | ~137K (Jan 2022) | ~16 Million | ~1.5% |
| 🇿🇦 South Africa | ~32K (Dec 2021) | ~5.4 Million | ~1.5% |

### 💡 Insights

- **USA** had the highest absolute peak (800K/day, Omicron) but relatively lower mortality vs Wave 2
- **India's Wave 2** was the most devastating relative to healthcare capacity
- **UK & Germany**, when normalised per million, actually surpassed India — highlighting the impact of wider testing
- **South Africa** showed waves earlier than others — acting as a global early warning signal for new variants
- **Weekend dip effect** is clearly visible in raw data, proving rolling averages are essential for true trend analysis

---

## 🔄 Rolling Average Explained

```
Raw Daily Cases  →  Noisy, weekend dips, reporting delays
7-Day Rolling    →  Smoothed weekly trend, removes day-of-week bias  
14-Day Rolling   →  Macro trend direction, best for policy decisions
```

> The 7-day window is the global standard used by **WHO**, **Johns Hopkins**, and **Our World in Data** for COVID-19 reporting.

---

## 📋 Excel Report — 5 Sheets

| Sheet | Contents |
|---|---|
| `Full_Timeseries` | Complete 5,346-row dataset |
| `Country_Summary` | Peak dates, totals, death rates per country |
| `Mortality_Stats` | Death rate, cases per million, Rt proxy |
| `India_Detail` | India-only timeseries with rolling averages |
| `USA_Detail` | USA-only timeseries with rolling averages |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading, rolling averages, weekly resampling |
| `numpy` | Wave simulation, numerical operations |
| `matplotlib` | All primary charts and subplots |
| `seaborn` | Heatmap visualisation |
| `scipy` | Automated peak detection via `find_peaks` |
| `openpyxl` | Multi-sheet Excel export |

---

## ⚙️ How to Run

### Step 1 — Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scipy openpyxl
```

### Step 2 — Clone the Repository
```bash
git clone https://github.com/riya-bhise/Syntecxhub_task_2.git
cd Syntecxhub_task_2/Week3_Project3_COVID19_Analysis
```

### Step 3 — Run the Script
```bash
python week3_project3_covid19_analysis.py
```

> **In IDLE:** Open the `.py` file → Press `F5` to run

All 7 charts, Excel report, and conclusions file are saved automatically inside `covid_output/`

---

## 📤 Output Files

| File | Description |
|---|---|
| `01_daily_cases_per_country.png` | 6-panel: raw + 7d rolling per country |
| `02_country_comparison_rolling_avg.png` | All countries on one timeline + wave markers |
| `03_cumulative_cases_comparison.png` | Absolute + per-million side-by-side |
| `04_peak_detection.png` | Auto-detected wave peaks annotated |
| `05_weekly_heatmap.png` | Country × Week intensity heatmap |
| `06_death_rate_comparison.png` | Mortality, cases/million, peak daily bars |
| `07_india_deep_dive.png` | India 4-panel deep analysis |
| `covid_analysis_report.xlsx` | 5-sheet structured Excel report |
| `conclusions_report.txt` | Written findings and wave analysis |

---

## 👤 Author

**Riya Bhise**
Syntecxhub Data Science Internship — Week 3

🌐 [www.syntecxhub.com](https://www.syntecxhub.com)
🔗 [GitHub Repository](https://github.com/riya-bhise/Data_Analysis_Project)

---

## 📄 License

This project was completed as part of the **Syntecxhub Internship Program**.
© 2026 Syntecxhub. All rights reserved.

---

<div align="center">

⭐ *If you found this project useful, consider starring the repository!* ⭐

</div>
