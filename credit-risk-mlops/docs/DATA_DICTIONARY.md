# Data dictionary — summary

See the [official UCI dataset page](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) for the authoritative source documentation.

| Feature family | Source columns | Meaning |
|---|---|---|
| Identifier | ID | Record identifier; excluded from modeling |
| Credit limit | LIMIT_BAL | Given credit amount, NT dollars |
| Demographics | SEX, EDUCATION, MARRIAGE, AGE | Demographic/categorical attributes; governance-sensitive |
| Repayment status | PAY_0, PAY_2…PAY_6 | Monthly repayment status; -1 indicates duly paid, positive values represent delay categories |
| Bill statements | BILL_AMT1…BILL_AMT6 | Monthly statement amounts, NT dollars |
| Previous payments | PAY_AMT1…PAY_AMT6 | Monthly previous payment amounts, NT dollars |
| Target | default payment next month | 1 = default, 0 = no default |

The source uses historical month numbering in field names. Preserve the original field definitions when interpreting the exact month represented by each suffix. Do not interpret `PAY_0` as a numeric amount; it is an ordinal repayment-status code.
