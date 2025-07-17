# Data sources

## UCI Default of Credit Card Clients (`credit_clients.csv.gz`)

| | |
|---|---|
| File | `data/credit_clients.csv.gz`, 30,000 rows and 25 columns, 1,065,536 bytes compressed with gzip and committed. Uncompressed it is a CSV of 4,682,251 bytes with LF line endings |
| Source | UCI Machine Learning Repository, dataset 350, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients, file https://archive.ics.uci.edu/static/public/350/data.csv |
| What it is | Credit card clients of one Taiwanese bank, with six monthly statements from April to September 2005 in New Taiwan dollars and a label for default on the payment due in October 2005 |
| Terms | CC BY 4.0, as the UCI page states. Redistribution is allowed with attribution |
| Citation | Yeh and Lien (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications* 36(2), pages 2473 to 2480. https://doi.org/10.1016/j.eswa.2007.12.020 |
| Accessed | June 27, 2025, the terms read on the UCI page and the file downloaded the same day |
| SHA 256 of the UCI file | `45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0` (2,897,080 bytes) |
| SHA 256 of the committed file | `293523f05dde64a99fce7435c02d2f60b307378152b2827db6d77e46d8e2f486` compressed, `c9e07ba9a8b34df7f74d4988abd909f5b540d72bfda04ca470b0fc9cf21cd8ef` uncompressed |

The licence allows redistribution with the citation above, so the whole dataset is committed and the notebooks run offline. At 2.9 MB the UCI file is over the 2 MB limit the pre-commit hook sets, so the committed copy is the cleaned table described below, compressed with gzip at level 9 and a zero timestamp so the bytes are reproducible. Every client is kept, and pandas reads the file directly with `pd.read_csv`.

### How the committed file was made

The UCI file was read once, its columns were renamed, the coded attributes were decoded and every amount and status was stored as a decimal number. No row was dropped, no value was filled in and the label was left as it was.

| UCI column | Name in the notebooks |
|---|---|
| `ID` | `id` |
| `X1` | `limit_bal` |
| `X2`, `X3`, `X4`, `X5` | `sex`, `education`, `marriage`, `age` |
| `X6` to `X11` | `pay_status_1` to `pay_status_6` |
| `X12` to `X17` | `bill_amt_1` to `bill_amt_6` |
| `X18` to `X23` | `pay_amt_1` to `pay_amt_6` |
| `Y` | `default` |

Suffix 1 is September 2005, the latest statement, and suffix 6 is April 2005. `pay_amt_k` is the amount paid in month k against the bill of the month before, so `pay_amt_1` pays `bill_amt_2`. Sex 1 and 2 became `male` and `female`. Education 1 to 4 became `graduate_school`, `university`, `high_school` and `other`, and marital status 1 to 3 became `married`, `single` and `other`, with the undocumented codes merged as the next table shows.

### Columns

| Column | Meaning | Use in the models |
|---|---|---|
| `id` | the row number in the UCI file, 1 to 30,000 | never, an identifier only |
| `limit_bal` | the credit limit the bank granted, in NT dollars | yes |
| `sex`, `age`, `marriage`, `education` | personal attributes | never, kept only for the fairness audit |
| `pay_status_k` | repayment status in month k, from minus 2 to 8 in this file | yes |
| `bill_amt_k` | statement balance in month k, negative for a credit balance | yes |
| `pay_amt_k` | amount repaid in month k | yes |
| `default` | 1 if the client defaulted on the October 2005 payment, otherwise 0 | the target |

The notebooks add ten columns, each computed from one client's own row. `months_late_1` is the months late in the latest month with the codes for not late counted as 0, `months_late_max_6m` the worst lateness over the six months, and `n_late_6m`, `n_paid_full_6m` and `n_no_balance_6m` count the months with a status of 1 or more, minus 1 and minus 2. `utilisation_1` and `utilisation_avg_6m` divide the latest and the average balance by the limit. `payment_ratio_1` and `payment_ratio_avg_6m` divide the latest repayment and the five latest repayments by the bills those repayments pay, held between 0 and 1, with nothing owed counted as fully repaid. `bill_growth_6m` is the latest balance minus the April balance over the limit. The audit groups the ages into under 30, 30 to 39, 40 to 49 and 50 and over.

### Undocumented codes

| Field | Documented | Found in the UCI file | Decision |
|---|---|---|---|
| education | 1 graduate school, 2 university, 3 high school, 4 others | 0 (14 rows), 5 (280) and 6 (51) | merged into `other`, which holds 468 clients. Education is used only for the audit |
| marriage | 1 married, 2 single, 3 others | 0 (54 rows) | merged into `other`, which holds 377 clients. Marital status is used only for the audit |
| `pay_status_k` | minus 1 paid duly, 1 to 9 months late | minus 2 (24,415 client months) and 0 (95,919 client months) | kept as distinct codes and read as no balance to pay and revolving credit with the minimum paid. This reading follows the usual interpretation of the authors' later clarification and is not part of the UCI documentation |
| `bill_amt_k` | statement amount | negative (3,932 client months) | kept as a credit balance |

Looked at month by month in the exploratory notebook, the codes behave oddly. Code 1, one month late, almost never occurs before September (28 times in August), while code 2 holds a steady share in all six months, and some clients move from revolving to two months late in a single month. One reading is that the months before September record any delay as 2, which only the bank could confirm. The count of late months does not depend on that reading, and the worst lateness takes the codes literally.

### Data audit

| Check | Value |
|---|---|
| Clients and columns | 30,000 and 25 |
| Defaulters | 6,636, a rate of 22.12% |
| Missing values | 0 |
| Duplicate ids | 0 |
| Age | 21 to 79 |
| Women and men | 18,112 and 11,888 |
| Education | 14,030 university, 10,585 graduate school, 4,917 high school and 468 other |
| Marital status | 15,964 single, 13,659 married and 377 other |
| Training and held out split, stratified with seed 42 | 24,000 and 6,000, both at 22.12% default |

The notebooks draw a sample of 2,000 clients at random within each outcome with seed 42, sorted by id, which keeps the default rate at 22.10%. The exploratory notebook checks the sample against the held out split. Group shares agree within about two points, and for 11 of 13 audit groups the held out default rate falls inside the sample's 95% interval. The sample's high school clients default at 30.8% against 25.7% in the held out split, so the sample runs about five points high for that group.

### What the data cannot show

The file covers one bank, one product and one half year in 2005, in Taiwan. It says nothing direct about Kenyan SACCO loans or mobile credit, and any model on it would have to be refitted and validated on a lender's own book.

The file has no application dates, so no model can be tested on a later period, and the split is a stratified random split. The label is a single missed payment one month ahead, not 90 days past due over a year.

The bank set the credit limits with information the file does not hold, so `limit_bal` partly records the bank's earlier judgment, and a model that uses the limit inherits that judgment.

The file holds no prices, interest margins or losses, so the margin of 15%, the loss given default of 75% and the rate of 4 KES per NT dollar that turn PDs into KES are assumptions. None of the associations in the file shows a cause.

## Looked at and not used

* UCI Statlog German Credit (dataset 144), https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data, CC BY 4.0, 1,000 applicants of a German bank with no dates. It would test the selection rule on a second book, and with 1,000 rows only cross validation would be informative. It is not part of these notebooks.
* SBA 7(a) loan level FOIA data, https://data.sba.gov/dataset/7a-504-foia, a US government work with approval dates that would allow an out of time test on small business loans. The full file is about 255 MB, the loans are a different product with no repayment history, and it is not part of these notebooks.
* Zindi African Credit Scoring Challenge has real Kenyan loan outcomes, but the competition rules forbid redistributing the data or publishing it on GitHub.
* FinAccess household survey microdata (KNBS) needs a portal login, allows only aggregate reporting and has no loan level default label.
* Home Credit Default Risk (Kaggle) falls under competition rules that restrict redistribution.
* Freddie Mac Single Family Loan Level data needs registration, restricts redistribution and covers US mortgages.
* Lending Club loan data is no longer distributed by Lending Club, and the mirrors carry unclear terms.
* Loan sets on Zenodo and Hugging Face described as Zimbabwean or Kenyan are synthetic, as the description of each set says.
* No open, licensed loan level dataset from a Kenyan lender could be found.
