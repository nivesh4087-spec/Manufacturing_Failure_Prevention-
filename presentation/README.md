# Presentation materials

## Novella presentation

1. [Novella presentation](novella-presentation.md) gives an 11-slide sequence with speaker cues, from the problem statement to the pilot proposal.
2. [System pipeline and feature guide](system-pipeline-and-features.md) explains training, inference, all 16 model inputs, and the evaluation.
3. [Demo and pilot guide](demo-and-pilot.md) provides tested demo readings, a CSV example, evaluator questions, and a proposed Novella pilot.

These materials use the Project 4 brief on smart ceiling-fan production. The original brief is retained locally as `presentation/local/ps_doc.docx`.

## Project records

- [Project submissions](submissions/) contains the original coursework write-ups.
- [Presentation figures](figures/) contains the sprint charts and concept illustrations. The optical inspection illustration depicts a proposed setup.
- [Held-out evaluation](../reports/metrics.json) records the measured performance of the calibrated predictor.

Run these commands after training to generate a current Markdown report and supplementary analysis figures.

```sh
python scripts/generate_project_report.py
python scripts/generate_project_figures.py
```

The report appears at `presentation/model-report.md`. Locally supplied Word and PDF exports are kept in `presentation/local/`.
