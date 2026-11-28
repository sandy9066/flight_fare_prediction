# Corrected Final Test-Set Error Analysis

## Scope and method

- Prediction rows analysed across the three selected models: 61,562.
- Analysis uses saved corrected chronological test predictions only.
- No models were trained and no preprocessing was refitted.
- Residual is defined as actual fare minus predicted fare.
- Positive residuals indicate underprediction; negative residuals indicate overprediction.
- MAPE is supplementary and can be sensitive to low actual fares.

## Validation-selected models

- Business: Random Forest Regression, baseline.
- Economy: Decision Tree Regression, date-enhanced.
- Combined: Random Forest Regression, date-enhanced.

## Model-level error metrics

 Dataset Feature_Configuration                    Model  Test_Rows       MAE      RMSE     R2  Median_Absolute_Error  Mean_Error_Actual_Minus_Predicted  Mean_Absolute_Percentage_Error  Underprediction_Rate_Pct  Overprediction_Rate_Pct  Exact_Prediction_Rate_Pct
business              baseline Random Forest Regression       9418 3209.8109 5038.3499 0.8359              1964.2492                         -1267.5158                          6.5540                   24.1665                  75.3132                     0.5203
combined         date_enhanced Random Forest Regression      30781 1532.5466 3043.2394 0.9819               737.3241                          -369.3143                         15.8357                   30.4961                  69.1271                     0.3769
 economy         date_enhanced Decision Tree Regression      21363  756.8073 1257.3863 0.5779               459.6716                          -190.7483                         17.0592                   31.4703                  57.3702                    11.1595

## Metrics by cabin class

 Dataset Feature_Configuration                    Model cabin_class  Test_Rows       MAE      RMSE     R2  Median_Absolute_Error  Mean_Error_Actual_Minus_Predicted  Mean_Absolute_Percentage_Error  Underprediction_Rate_Pct  Overprediction_Rate_Pct  Exact_Prediction_Rate_Pct
business              baseline Random Forest Regression    Business       9418 3209.8109 5038.3499 0.8359              1964.2492                         -1267.5158                          6.5540                   24.1665                  75.3132                     0.5203
combined         date_enhanced Random Forest Regression    Business       9418 3215.4103 5225.3103 0.8235              1705.0073                          -507.6046                          6.5370                   34.2323                  64.8970                     0.8707
combined         date_enhanced Random Forest Regression     Economy      21363  790.6465 1143.3023 0.6511               577.8117                          -308.3482                         19.9351                   28.8489                  70.9919                     0.1592
 economy         date_enhanced Decision Tree Regression     Economy      21363  756.8073 1257.3863 0.5779               459.6716                          -190.7483                         17.0592                   31.4703                  57.3702                    11.1595

## Date-level metrics

 Dataset Feature_Configuration                    Model Travel_Date  Test_Rows       MAE      RMSE     R2  Median_Absolute_Error  Mean_Error_Actual_Minus_Predicted  Mean_Absolute_Percentage_Error  Underprediction_Rate_Pct  Overprediction_Rate_Pct  Exact_Prediction_Rate_Pct
business              baseline Random Forest Regression  2022-03-27       1951 3841.5517 5681.9725 0.7960              2606.5741                         -1589.6425                          7.9476                   23.6802                  76.3198                     0.0000
business              baseline Random Forest Regression  2022-03-28       1934 3097.5944 4846.5468 0.8446              1933.1080                         -1104.3743                          6.3585                   25.6980                  73.8883                     0.4137
business              baseline Random Forest Regression  2022-03-29       1790 3345.8910 5310.3835 0.8266              2141.6103                         -1201.7816                          6.8270                   25.0279                  74.4693                     0.5028
business              baseline Random Forest Regression  2022-03-30       1853 2992.3695 4816.0842 0.8511              1764.4454                         -1066.1071                          5.9283                   24.4468                  74.7437                     0.8095
business              baseline Random Forest Regression  2022-03-31       1890 2756.8142 4436.6315 0.8651              1656.9737                         -1361.6536                          5.6706                   22.0106                  77.0899                     0.8995
combined         date_enhanced Random Forest Regression  2022-03-27       6314 1734.4496 3320.8689 0.9783               827.6331                          -319.8958                         17.5671                   31.4697                  68.2452                     0.2851
combined         date_enhanced Random Forest Regression  2022-03-28       6160 1494.3915 3002.4531 0.9825               681.8370                          -281.7617                         13.5814                   32.5487                  67.0779                     0.3734
combined         date_enhanced Random Forest Regression  2022-03-29       6072 1504.3981 3121.0180 0.9809               719.0143                          -360.7792                         15.7835                   28.7879                  70.8169                     0.3953
combined         date_enhanced Random Forest Regression  2022-03-30       6078 1475.7148 2987.8755 0.9827               708.6781                          -373.7633                         15.3053                   30.0099                  69.6117                     0.3784
combined         date_enhanced Random Forest Regression  2022-03-31       6157 1447.5311 2748.2508 0.9850               760.3955                          -511.6134                         16.8908                   29.6086                  69.9367                     0.4548
 economy         date_enhanced Decision Tree Regression  2022-03-27       4363  869.6617 1448.8042 0.4964               543.4398                          -154.5413                         18.4118                   33.1653                  58.4919                     8.3429
 economy         date_enhanced Decision Tree Regression  2022-03-28       4226  739.8292 1245.7631 0.5775               432.0947                          -193.0296                         16.7740                   31.2115                  56.6257                    12.1628
 economy         date_enhanced Decision Tree Regression  2022-03-29       4282  717.0373 1197.4335 0.6017               441.4095                          -248.1847                         16.9215                   29.2620                  58.0570                    12.6810
 economy         date_enhanced Decision Tree Regression  2022-03-30       4225  722.0081 1215.7368 0.6000               429.8677                          -197.3330                         16.5862                   30.5089                  57.6095                    11.8817
 economy         date_enhanced Decision Tree Regression  2022-03-31       4267  732.5951 1153.1906 0.6252               450.0000                          -161.3521                         16.5651                   33.1615                  56.0347                    10.8038

## Interpretation guide

- MAE is the average absolute fare error in the dataset's fare units.
- RMSE penalises larger errors more strongly than MAE.
- R² measures explained variation relative to predicting the mean of the evaluated subset.
- Mean residual above zero indicates average underprediction; below zero indicates average overprediction.
- Underprediction and overprediction rates exclude exact-zero residuals.
- Date-level results are descriptive and do not establish causal effects.

## Data limitation

This analysis groups by cabin class and travel date. Airline, route, stop count, and journey duration are not assumed to be present in the prediction metadata. Route- or airline-level attribution requires those fields to be retained and aligned row-for-row with the saved test predictions.

## Generated figures

Figures are saved in `reports/corrected_v2/figures/` with the prefix `corrected_error_`.
