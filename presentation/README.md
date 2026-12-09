# Presentation materials

- [Project submissions](submissions/) contains the original coursework write-ups.
- [Presentation figures](figures/) contains the sprint charts and concept illustrations. The optical inspection illustration depicts a proposed setup.
- [Held-out evaluation](../reports/metrics.json) records the measured performance of the calibrated predictor.

Run these commands after training to generate a current Markdown report and supplementary analysis figures.

```sh
python scripts/generate_project_report.py
python scripts/generate_project_figures.py
```

The report appears at `presentation/model-report.md`. Locally supplied Word and PDF exports are kept in `presentation/local/`.
