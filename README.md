# NYC capital projects: 12-month delay risk

New York City publishes a snapshot of its major construction projects three times a year. This project uses those snapshots to answer one question: **which projects will move their forecast finish more than 90 days later within about 12 months?**

The result is a ranked watch list of 1,412 active projects and a small dashboard.

![One project and its changing finish dates](figures/1_one_project.png)

This is what a delay looks like in the data. The agency expected this marina to be finished in November 2025. Three years later, the expected date was February 2027.

## Dashboard

![Dashboard with the watch list](figures/dashboard.png)

## Results

![Comparison of the three models](figures/6_model_comparison.png)

The model was tested on 7,667 past forecasts from 1,907 projects. Every forecast used only data that was available on that date.

| Model | Error (Brier, lower is better) | Ranking inside one agency (AUC) | Real delays in the top 100 |
|---|---|---|---|
| Simple rule: past delay rate by agency and phase | 0.235 | 0.601 | 76 |
| XGBoost with schedule data | 0.218 | 0.698 | 81 |
| **XGBoost with schedule and budget data** | **0.211** | **0.722** | **85** |

A random list of 100 projects would contain about 51 real delays. The final model lowers the error of the simple rule by 0.025 (95% interval 0.019 to 0.030), which is about 10%.

The simple rule finds many delays because some agencies are often late, but it cannot say which project of an agency needs attention. That is where the model helps most.

![Slip rate by agency](figures/4_agencies.png)

## Three problems that change the result

1. **Finished projects disappear.** The city removes a project soon after it finishes. If these projects are ignored, 1,277 cases are lost and the delay rate looks like 51.1% when it is 47.6%. I recovered their actual finish dates.

   ![Finished projects slip less](figures/2_disappearing_projects.png)

2. **Answers arrive late.** The outcome of a forecast is known only three snapshots later. Training therefore stops three snapshots before each test, so the model never learns from an answer that did not exist yet.

   ![Test design with a gap](figures/3_test_design.png)

3. **A budget works like a fingerprint.** Budget amounts are almost unique, so a model can recognize a project instead of learning a pattern. When the tested projects were removed from training, the gain from the budget fell from 0.0075 to 0.0061. Most of it remained.

   ![Improvement with 95% intervals](figures/7_certainty.png)

## What the model looks at

![Most important inputs](figures/5_drivers.png)

Past delays add little. A project that was just delayed is not much more likely to be delayed again.

## Limits

- The model was not shown to work for completely new projects. On 652 of them, its advantage over the simple rule was uncertain.
- Its probabilities are too extreme at both ends. Projects with a predicted risk above 80% slipped 80% of the time, while the average prediction was 87%.

  ![Predicted and real risk](figures/8_trust.png)

- The data comes from the owner's side. It has no crews, quantities, unit costs or weather, so this is not a contractor's estimate.
- "About 12 months" means three snapshots, which covered 265 to 393 days.
- Some projects share one budget line, so budgets must not be added together.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

The dashboard works directly, because its three data files are included. To repeat the whole analysis, download these files from NYC Open Data into `Data/` and run the notebooks from 01 to 07:

| Save as | Dataset |
|---|---|
| `export.csv` | [Citywide Schedule History and Variance](https://data.cityofnewyork.us/d/95tx-snak) |
| `export (1).csv` | [Citywide Budget Spend History and Variance](https://data.cityofnewyork.us/d/qj5n-h5qp) |
| `export (2).csv` | [Citywide Budget and Schedule](https://data.cityofnewyork.us/d/fb86-vt7u) |

The city updates these files, so newer downloads will give different numbers. This analysis used files downloaded on December 27, 2026. XGBoost results can also differ slightly between computers.

Run the tests with `pytest`.

## Files

| File | Content |
|---|---|
| `notebooks/01_check_data.ipynb` | Data check and the disappearing projects |
| `notebooks/02_build_table.ipynb` | One clean table and a test for future information |
| `notebooks/03_baseline.ipynb` | Test design and the simple rule |
| `notebooks/04_xgboost.ipynb` | XGBoost with schedule data |
| `notebooks/05_budget.ipynb` | Budget data and the fingerprint test |
| `notebooks/06_watch_list.ipynb` | Predictions for the September 2026 snapshot |
| `notebooks/07_visual_summary.ipynb` | The whole project in eight charts |
| `src/evaluate.py` | Splits and scores used by every notebook |
| `app.py` | Dashboard |

## How it was built

I built this project with an AI assistant (Claude), which wrote the code, the tests and the first version of the notes. I ran every notebook on my own computer and compared the results with a second run on another system. That comparison found a real error: pandas 3 accepts the year 3026 as a valid date, and pandas 2 does not.

This is an independent student project. It is not connected to the City of New York.

Hamid R. Amin
