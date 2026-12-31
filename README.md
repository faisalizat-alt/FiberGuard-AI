# FiberGuard AI

Faisal Rahman • FTTH optical monitoring research prototype

Which fiber links should an analyst review first? FiberGuard uses 24 hourly optical power readings to rank simulated links by the risk of low power during the next six hours.

## Try the demo

Extract the archive and open index.html in a browser. No server or installation is needed. Select a link to inspect its power history and risk drivers. Simulate a power shift, then open Model evaluation and move the alert threshold to see how the number of missed events and false alarms changes. Export scores to inspect the sample in a spreadsheet.

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. From this folder run

```sh
python -m pip install -r requirements.txt
python model.py
python -m unittest -v
```

The script regenerates metrics.json and builds index.html from dashboard.in. With Node.js installed, run `node check.cjs` to compare the browser calculations with the Python output and exercise the controls.

## Synthetic test results

Training uses 6,000 simulated links (seed 41). Testing uses 1,500 separate links (seed 77) from the same simulator. An event means at least one future reading at or below −27 dBm. This illustrative limit includes links already below it. A low reading alone cannot establish a service outage.

| Alert rule | Detected | Missed | False alarms | True negatives |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression at 50% | 155 | 66 | 34 | 1,245 |
| Latest reading at or below −27 dBm | 116 | 105 | 1 | 1,278 |

The model detected 39 additional events at the cost of 33 additional false alarms. A separate classifier identified 91.7% of simulated signal patterns correctly. These patterns cannot establish physical fault causes. Across the six forecast hours, ridge regression had slightly higher mean absolute error (0.755 dB) than repeating the latest reading (0.747 dB).

## Next evaluation

Independent field validation is pending. Before operational use, agree on equipment-specific thresholds with an operator, obtain permission for de-identified telemetry, and reserve later dates and unseen sites for testing. Freeze the alert rule before evaluation. Report new events separately from persistent low readings, measure warning time and false alerts per day, and compare predictions with confirmed service incidents. Keep operator data out of the public repository.
