# Credit Default Risk

The notebooks fit a late payment rule, a weight of evidence points scorecard and gradient boosting to 30,000 credit card clients of a Taiwanese bank, test whether the flexible model beats the scorecard by more than a margin fixed in advance, check whether its probabilities can be priced, audit who carries its errors, explain the scores of six example applicants and ask how much of the approval cutoff the data settles. The data comes from one bank in 2005, so every rate and KES figure describes that book under illustrative economics and forecasts nothing for a Kenyan lender.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)

## The question

The project asks where a lender should draw the approval line, and what that line does to the people on either side of it. Which parts of a six month repayment record carry the risk, and which rest on undocumented codes? Which characteristics does a scorecard keep, and how far can each one move a score? Does gradient boosting beat the auditable scorecard by more than 0.01 of cross validated ROC AUC, and does the answer change on a book of 2,000 clients? Can the probabilities be multiplied by money, and on which groups do the wrongful declines fall? Why does each example applicant get the score and the reasons it does? How much of the cutoff rests on the margin and loss assumptions? A client is approved when the probability of default (PD) is below the margin over the margin plus the loss given default, 16.7% with an illustrative margin of 15% and a loss given default of 75%. Exposures are the credit limit at 4 KES per New Taiwan dollar, also illustrative.

## The data

`data/credit_clients.csv.gz` is the UCI Default of Credit Card Clients dataset, 30,000 clients with a credit limit, sex, education, marital status, age and six monthly statements from April to September 2005, each with a repayment status, a bill and a payment. The label is default on the payment due in October 2005, and 6,636 clients defaulted, a rate of 22.12%. Sex, age, marital status and education stay out of every model and are kept only for the audit. With no application dates in the file, every model is validated on a stratified random split of 24,000 training clients and 6,000 held out clients with seed 42. Several notebooks also draw a stratified sample of 2,000 clients with the same seed, the size of a small lender's book, to show what a lender with few clients would get. [DATA_SOURCES.md](DATA_SOURCES.md) gives the source, the terms, the meaning of each column, the codes the documentation leaves undefined and the datasets that were looked at and left out.

## Results

Four approaches run on the same five folds repeated twice of the 24,000 training clients. The rule fixed before the first run ships the scorecard unless the gradient boosting variant with the lower cross validated Brier score beats the scorecard by more than 0.01 of mean ROC AUC. Each model is then fitted on all 24,000 and scored once on the 6,000 held out clients. The intervals come from 1,000 bootstrap resamples of the held out clients, and the figures from the Model Training and Model Evaluation notebooks.

| Approach | CV ROC AUC (mean ± sd) | Held out ROC AUC (95% bootstrap interval) | Held out Brier |
|---|---|---|---|
| Rule, decline if the latest payment is late | 0.7112 ± 0.0070 | 0.7010 (0.6840 to 0.7174) | 0.1428 |
| WoE points scorecard | 0.7711 ± 0.0070 | 0.7548 (0.7393 to 0.7702) | 0.1403 |
| Gradient boosting with monotone constraints | 0.7851 ± 0.0052 | 0.7784 (0.7639 to 0.7933) | 0.1352 |
| Gradient boosting with isotonic calibration (shipped) | 0.7859 ± 0.0045 | 0.7810 (0.7666 to 0.7954) | 0.1346 |

Calibrated gradient boosting is the model that ships. It leads the scorecard by 0.0148 in cross validation and wins all 10 folds, and on the held out clients its paired gain is 0.0262 (0.0183 to 0.0347), above zero in every resample. The same rule run on the 2,000 client sample ships the scorecard, which leads the better gradient boosting variant by 0.0198 and leads at every training size from 400 to 1,600. Adding sex, age, marital status and education as inputs would gain at most 0.0015. The shipped model's mean PD on the held out clients is 22.15% against 22.12% observed, no decile sits more than 1.6 points from the diagonal, and the model removes 21.8% of the Brier error of giving every client the default rate.

The Calibration and Threshold Choice notebook compares cutoff policies on the 6,000 held out clients.

| Policy | Approved | Bad rate among the approved | Repayers declined | Defaulters approved | Profit in KES |
|---|---|---|---|---|---|
| Approve everyone | 100.00% | 22.12% | 0 | 1,327 | -52.6 million |
| Rule, decline if the latest payment is late | 77.93% | 14.26% | 664 | 667 | 133.0 million |
| Model at the rule's volume | 77.93% | 13.05% | 607 | 610 | 149.7 million |
| Model at the break even PD of 16.7% | 55.12% | 10.01% | 1,697 | 331 | 185.8 million |

At break even the model declines 5.1 repayers for each defaulter it approves, close to the 5 to 1 ratio of a default's loss to a repayer's margin. Out of fold profit on the training clients peaks at a cutoff of 18%, one point above break even. On the 2,000 client sample profit runs from KES 50.6 million at a 15% cutoff through 54.2 million at 17% to 51.6 million at 23%, while approvals move from 49.2% to 71.9%, so inside that band the line mostly decides how many people are served and does little to the riskiness of the book. Ranking is weak among clients who paid the latest bill on time (AUC 0.690), and 93.0% of the defaulters the model approves had no late payment in six months. Wrongful declines at break even fall most on high school graduates (42.8% of the group's repayers) and clients under 30 (40.1%), and the lowest impact ratio is 0.805, for high school graduates, just above the four fifths screen. The rule's lowest ratio in the same attribute is 0.928.

The Feature Engineering notebook reproduces the leak that inflated the first version of this project. A rolling average of the default label over neighboring rows includes each client's own label, and on the 2,000 client sample it lifts the cross validated ROC AUC of gradient boosting from 0.740 to 0.911. Without the client's own row the same feature adds nothing.

## The notebooks

Read the notebooks in this order. Each one reads `data/credit_clients.csv.gz`, draws its split and sample with seed 42 and rebuilds every feature and model it needs, so any notebook also runs on its own. The run times come from the committed run and move with the load on the machine.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Credit_Default_Risk_Exploratory_Data_Analysis_%28EDA%29.ipynb) | Is a 2,000 client sample a fair stand in for the book, what does the repayment history say, what do the undocumented codes mean, how do the audit groups differ, and what does the late payment rule do? | about 10 seconds |
| [Feature Engineering](notebooks/Credit_Default_Risk_Feature_Engineering.ipynb) | Which characteristics separate repayers from defaulters, how stable is that ranking, how does the scorecard turn bins into points, and how did the 2025 feature leak the label? | about 20 seconds |
| [Model Training](notebooks/Credit_Default_Risk_Model_Training.ipynb) | Does gradient boosting beat the scorecard by more than the margin, does the gain hold up on held out clients, and does the answer change on 2,000 clients? | about a minute |
| [Model Evaluation](notebooks/Credit_Default_Risk_Model_Evaluation.ipynb) | How well does the shipped model rank clients it never saw, are its probabilities right, where does ranking break down, and on whom do the wrongful declines fall? | about 30 seconds |
| [Scoring the Example Applicants](notebooks/Credit_Default_Risk_Scoring_the_Example_Applicants.ipynb) | How far is each of six example applicants from the cutoff, which characteristics cost each one points, and how much clean history would turn a decline into an approval? | a few seconds |
| [Calibration and Threshold Choice](notebooks/Credit_Default_Risk_Calibration_and_Threshold_Choice.ipynb) | How much does the cutoff depend on the assumptions, does profit peak at break even, what does drift in the PDs cost, and how does the fairness screen move with the line? | about 30 seconds |

## Quickstart

```bash
make setup       # uv sync --locked into .venv
make notebooks   # rerun all notebooks in place and keep the outputs
make check       # ruff, then execute every notebook without saving
```

The dataset is committed, so nothing needs the network after `make setup`. `uv run jupyter lab` opens the notebooks when jupyterlab is installed in `.venv`. The project does not list jupyterlab as a dependency, so on a fresh setup `uv run --with jupyterlab jupyter lab` adds it for that session only. `make help` lists every target.

## Project structure

```text
Credit-Default-Risk/
├── data/
│   └── credit_clients.csv.gz   UCI Default of Credit Card Clients, 30,000 rows, cleaned and compressed
├── notebooks/
│   ├── Credit_Default_Risk_Exploratory_Data_Analysis_(EDA).ipynb
│   ├── Credit_Default_Risk_Feature_Engineering.ipynb
│   ├── Credit_Default_Risk_Model_Training.ipynb
│   ├── Credit_Default_Risk_Model_Evaluation.ipynb
│   ├── Credit_Default_Risk_Scoring_the_Example_Applicants.ipynb
│   └── Credit_Default_Risk_Calibration_and_Threshold_Choice.ipynb
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── DATA_SOURCES.md
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.12 and 3.13 |
| Environment | uv with `uv.lock`, `package = false` |
| Data | pandas, NumPy |
| Models and metrics | scikit-learn (logistic regression on weight of evidence bins, histogram gradient boosting with monotone constraints, isotonic calibration, repeated stratified cross validation) |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel |
| Lint and format | ruff, pre-commit |

## Limitations and next steps

Every result describes credit card clients of one Taiwanese bank over one half year in 2005, measured on one split of 6,000 held out clients. The file has no application dates, so nothing here shows how the model ages, and the label is a single missed payment one month ahead, not a long default. The scorecard and the model would have to be refitted and validated on a lender's own book before any use, and a SACCO's loans, members and economics differ from this bank's cards.

Most of the defaulters the model approves look like repayers on every column the file has, so no model on these columns can find those defaulters without also declining the repayers who look the same. The bank set the credit limits with information the file does not hold, so any model that uses the limit inherits that earlier judgment, and on the sample clients under 30 hold a median limit of 90,000 NT dollars against 200,000 for clients aged 30 to 39 with no worse lateness. Two of the repayment status codes are undocumented, and the months before September seem to record any delay as two months late.

The margin, the loss given default and the KES exchange rate are assumptions, and the profit figures inherit any error in those assumptions. The fairness audit shows who carries the errors at each cutoff and does not say what gap a lender should accept. The reasons in the scoring notebook come from the scorecard fitted on 2,000 clients, and two of the reasons name things that sound like strengths, paying in full and a falling balance, because the data shows both going with higher default.

A lender's own book with application dates would allow an out of time test and a recalibration on recent outcomes. Outcomes for applicants who were declined would allow a check of the wrongful declines that this file cannot see. The wording of the two confusing reasons is worth testing with applicants, without changing the points the data supports.
