# NetResilience AI

An offline research prototype for comparing anomaly detectors and reviewing network flow alerts. The main question is how requiring agreement between detectors changes false alarms and missed events.

## Quick start

Use Python 3.12 in an activated virtual environment. From this folder, run the following commands.

```sh
python -m pip install -r requirements.txt
python demo.py
python triage.py
python -m unittest discover -s tests -v
python -m streamlit run app.py --server.address 127.0.0.1
```

In the sidebar, select **Synthetic software demo** and start training for supervised comparisons. Select **Saved anomaly models** and upload example_flows.csv for the two-model review queue. Run demo.py before using saved models or the test suite. Rerunning demo.py replaces generated examples and fitted demo models.

## Methods

- A reconstruction autoencoder and an isolation forest learn from artificial normal records. Their original thresholds use the 99th percentile of held-out normal calibration scores.
- The queue groups rows by the number of detectors that flagged them. Ties use the smaller score-to-cutoff ratio, highest first. The largest reconstruction error identifies one input feature. Agreement does not measure severity or establish a cause.
- results/comparison.csv compares four alert rules at five percentiles, with and without matching input vectors. The synthetic generator intentionally shifts feature distributions between groups. Its results demonstrate software behavior only.
- The separate supervised path compares logistic regression, random forest and XGBoost. It removes test rows with exact matches on the supervised training features.

## Optional local research

For authorized labeled CSV partitions following the UNSW-NB15 feature schema, run the command below with a fresh output folder. See engine.py for field names. Use label 0 for normal and 1 for attack. Confirm the original partitions, source terms and permissions independently.

```sh
python benchmark.py TRAIN.csv TEST.csv private/run01
```

The supervised and anomaly paths use different feature sets and overlap policies. Check convergence warnings, class balance and evaluation cohorts before drawing conclusions. Reference for the schema is Moustafa and Slay, UNSW-NB15 (2015). No UNSW data or trained weights are included.

## Limitations

This is an experimental decision-support demo. It does not capture traffic or block connections. No independent validation, production readiness, operational time savings or deployment is claimed. Keep generated outputs and real traffic records local. Use only synthetic examples when reporting issues.
