# Flight Fare Prediction
## Raw Dataset Cleaning Report

### 1. Overview

Two original datasets were processed independently:
Business and Economy.

### 2. Dataset Reconciliation

| Dataset | Original Rows | Exact Duplicates | Rejected | Clean Rows |
|---|---:|---:|---:|---:|
| Business | 93,487 | 0 | 0 | 93,487 |
| Economy | 206,774 | 2 | 0 | 206,772 |

| **Total** | **300,261** |
| **2** | **0** |
| **300,259** |

### 3. Cleaning Operations

The following operations were applied:

1. Standardised source column names.
2. Removed unnecessary whitespace.
3. Converted fare values to numeric.
4. Parsed travel dates using DD-MM-YYYY.
5. Standardised departure and arrival times.
6. Converted flight duration into minutes.
7. Extracted the number of stops.
8. Extracted stopover descriptions.
9. Identified exact source-level duplicate records.
10. Quarantined observations with invalid travel dates or fares.

### 4. Data Preservation

- Original raw CSV files were not modified.
- Original source columns were retained in the cleaned datasets.
- Feature-identical observations were preserved.
- Statistical outliers were not removed.
- No model features were selected or discarded.

### 5. Additional Parsing Diagnostics


#### Business

- Duration parsing failures: 0
- Stop parsing failures: 0
- Departure time parsing failures: 0
- Arrival time parsing failures: 0

#### Economy

- Duration parsing failures: 0
- Stop parsing failures: 0
- Departure time parsing failures: 0
- Arrival time parsing failures: 0

### 6. Output Files

- business_clean.csv
- economy_clean.csv
- combined_clean.csv
- business_duplicates.csv
- economy_duplicates.csv
- rejected_records.csv

### 7. Conclusion

The cleaning stage has been completed and its outputs have
been reconciled against the original datasets.

Feature engineering, outlier treatment, feature selection
and model development are reserved for subsequent stages.
