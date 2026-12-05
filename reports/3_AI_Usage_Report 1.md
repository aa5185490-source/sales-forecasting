# AI Usage Report: ARTI303 Final Project (Sales Forecasting)

**Team:** Fafad alhobeshe, Nawaf althabit, Zyad alshahrani, Hussain alhamadah, Abdullah aldossary
## 1. Tools used

| Tool | How it was used |
|---|---|
| **Claude (Anthropic)**, via the Claude chat app | Planning, topic and dataset suggestions, writing and refactoring Python code, writing tests, drafting the report text, building the report PDF and charts, running the code and tests in its own sandbox. |
| Claude's web search | Looking up which Superstore datasets exist on Kaggle. It did not verify the license; the team read the license field on the Kaggle page themselves. |
| Python libraries (not AI tools, acknowledged for completeness) | pandas, NumPy, scikit-learn, matplotlib, PyYAML, joblib, Streamlit, pytest, ReportLab, Playwright (used for screenshots). |

No pretrained model and no external AI API is used inside the application. The Random Forest is trained locally with scikit-learn.

## 2. Prompt log

Prompts were written in Arabic and are paraphrased in English below. Replace with the exact wording if the instructor asks for it.

| # | Team prompt (paraphrased) | Assistance generated |
|---|---|---|
| 1 | Uploaded the project guidelines and asked for a short summary of what the project requires. | Summary of requirements, deliverables and grading rubric. |
| 2 | "I want to choose a topic." | List of topic ideas per use case with a recommendation. |
| 3 | Chose the time-series sales forecasting idea. | Suggested title, candidate Kaggle datasets, and how the idea covers each requirement. |
| 4 | Asked for a spreadsheet of that draft. | problem_definition.xlsx. |
| 5 | Asked whether the draft must be a PDF; asked to save it for the full PDF later. | Explanation of the required report sections; the team asked that everything written be kept for the final report. |
| 6 | Chose the Superstore dataset; asked where the license is (screenshot) and pasted the dataset description. | Data Source and Ethics section; pipeline plan on the dataset's columns. |
| 7 | Asked to continue and to save everything written. | Project structure, model plan, suggested work split. |
| 8 | "Go" (several times, one per module). | Code and tests for: configuration, logging, loading, validation and cleaning; EDA and charts; features, baselines, Random Forest and evaluation; pipeline and Streamlit app. |
| 9 | Asked if the code can run in PyCharm. | Setup steps for PyCharm. |
| 10 | Asked whether the code is complete. | List of what was missing (export, summary, reports, real-data run, GitHub). |
| 11 | Asked how to run on the real Superstore file, then uploaded it and asked the AI to run it. | Real-data run, results tables and charts. |
| 12 | Approved monthly forecasting as the main mode. | Export module, rolling backtest, command-line runner, updated spreadsheet and configuration. |

## 3. What the AI generated

- **Code:** all modules under `src/`, `app.py`, `run_eda.py`, `run_pipeline.py`, `make_sample_data.py`, `config.example.yaml`, `requirements.txt`, README and the first version of the 91 tests.
- **Documents:** the Problem Definition draft and spreadsheet, the Data Source and Ethics section, the project report PDF and this report.
- **Analysis help:** the choice of baselines, the evaluation protocol (single test window plus rolling backtest) and the interpretation of results in the report.

## 4. Verification and corrections

Generated code was not accepted on trust. It was checked by running the test suite (91 tests passing at submission), running the full workflow on the real Superstore file, viewing the generated charts, and running the Streamlit app in a real browser to inspect screenshots.

| # | Problem found | How it was found | Correction |
|---|---|---|---|
| 1 | A test expected duplicate rows to stay after identity columns were dropped. | First pytest run failed. | Test expectation corrected (such rows become identical and collapse into one). |
| 2 | A test for "model with too little data" used a series long enough to train. | Test failed with a missing key. | Test data shortened so the case is really tested. |
| 3 | The first Random Forest produced flat forecasts on a series with a trend (tree models cannot predict outside the range seen in training) and lost to the naive baseline. | A test asserting the forest beats naive failed. | Model redesigned to predict the difference from the recent average level, then add the level back. On the synthetic series the error fell to about 36 against about 119 for naive. |
| 4 | Shell command with brace expansion created a stray folder and skipped files. | Output showed "No such file or directory". | Commands rewritten; stray folder removed. |
| 5 | `run_eda.py` printed "0 rows removed" because it compared the cleaned data with itself. | Noticed on the first real-data run. | Summary now compares raw and cleaned data (9,994 to 9,993). |
| 6 | App cosmetics: truncated period metric, time "00:00:00" shown in dates, forecast table index with times. | Screenshots reviewed. | Fixed in `app.py`. |
| 7 | On the synthetic sample the best weekly model was a flat line; on real data weekly forecasts were also poor (WAPE 39% or more). | Real-data run. | The team approved making monthly aggregation the main mode; the problem definition was updated. |
| 8 | The AI overwrote `src/pipeline.py`, `src/export.py` and `run_pipeline.py` before noticing that tests, `app.py` and parts of `evaluate.py` had been edited elsewhere. | Timestamps and unexpected tests found. | Files rebuilt to satisfy the existing tests; duplicate function removed; `run_train.py` replaced by `run_pipeline.py`. **Any manual team edits in those three files may have been lost and should be compared.** |
| 9 | A number in the notes ("error from about 130") had not been measured. | Re-checking claims before the report. | Replaced by the measured values (about 119 and about 36). |
| 10 | The forecast chart in the report showed an old error band (18,158) while the text said 12,471. | Visual review of the PDF. | Chart regenerated from the current code. |
| 11 | The AI could not check the dataset license itself. | It said so. | The team read the Kaggle page; the report records "Other (specified in description)" and the educational-use statement. |

## 5. What the team did and what the AI did

The AI wrote most of the code and text. The team's own contribution, to be stated truthfully by each member, is below.

**Decisions made by the team (recorded in the conversation):** choosing sales forecasting as the topic, choosing the Superstore dataset, checking the dataset license on Kaggle, removing a non-member from the team list, assigning tasks randomly, providing the real dataset and running it, and approving monthly forecasting as the main mode.

**Individual part:**

| Member | Assigned part | What I read, ran, changed or wrote myself | What the AI wrote for me |
|---|---|---|---|
| Abdullah aldossary | Loading, validation, cleaning, configuration, logging, tests | *Reviewed the generated code for data loading, cleaning, and YAML configuration; ran the unit tests (pytest) on the real Superstore CSV; verified the privacy logic (dropping customer IDs/names) and confirmed why one duplicate row was removed after dropping identifiers.* | `data_loader.py`, `cleaning.py`, `config.py`, `logger.py` and their tests |
| Fafad alhobeshe | EDA and visualizations | *Reviewed eda.py and executed run_eda.py on the real dataset; inspected all generated plots (trend, seasonality, category mix, discount vs. profit); caught and fixed the issue where the summary script initially reported 0 removed rows.* | `eda.py`, `run_eda.py`, `test_eda.py` |
| Nawaf althabit | Features and models | *Reviewed features.py and models.py to verify no data leakage occurred; ran tests comparing the Random Forest against the baselines; identified the flat-forecast issue on trending data and tested the redesigned difference-from-mean prediction approach.* | `features.py`, `models.py` and tests |
| Zyad alshahrani | Evaluation and Streamlit app | *Reviewed evaluate.py, pipeline.py, and app.py; ran the Streamlit web app locally in a browser, tested edge cases (invalid CSVs, short history), and identified UI/formatting issues (such as date timestamps and truncated metrics) for fixing.* | `evaluate.py`, `pipeline.py`, `app.py` and tests |
| Hussain alhamadah | README, report, AI usage report, presentation | *Verified all metrics, tables, and charts across the report PDF against the actual pipeline outputs; checked the Kaggle dataset license details manually; updated the problem definition after switching to monthly forecasting and structured the final presentation.* | Draft of the report and this document |

Every member must be able to explain their part during the demonstration.

## 6. Acknowledgements

- Dataset: Superstore Dataset by Vivek Chowdhury on Kaggle (credited by the author to the Tableau community site; educational use only).
- Code libraries listed in Section 1; no external code or pretrained models were copied into the project.
- AI assistance: Claude (Anthropic), as described above.
