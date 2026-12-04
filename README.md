# Declared provenance and engagement in emotional stories

This repository has the code for a group project in the DTU course 02455 Experiment in Cognitive Science (autumn 2026). It goes together with our written report, and it shows how we ran the sessions and analysed the data.

**Authors:** Tommaso Godino, Claudia Granado and Carlos Lucero

## The study in short

We wanted to know if people react differently to a story when they believe a human wrote it instead of an AI. Each participant listened to four audio dialogues of about 4 minutes. Before each one, we told them it was written either by a human or by AI. The label was assigned at random, so the same story was "human" for some people and "AI" for others.

We measured two things.

- **Engagement.** After each story, participants filled in a questionnaire based on the Narrative Engagement Scale (12 items, 1 to 7).
- **Heart rate synchrony.** Participants wore a chest sensor (Firstbeat Bodyguard 2). We checked how similar the heart rates of different listeners were during the same story.

Our hypotheses were

- **H1.** Engagement is higher when the story is labelled as written by a human.
- **H2a.** The stories make listeners' heart rates move together, above chance.
- **H2b.** This synchrony is higher when listeners believe the story is human.

## Main results

- **H1 was supported.** Engagement was about half a point higher (on the 1 to 7 scale) with the Human label (p = .005).
- **H2a was partly supported.** Heart rates synchronised above chance in two of the four stories, but which stories passed the test depended on how the data were cleaned.
- **H2b was not supported.** Pairs of listeners who both heard the Human label were not more synchronised than pairs who both heard the AI label (p = .58).

All the numbers are in the `results/` folder and in the report.

## What is in this repository

| Folder | What it has |
| --- | --- |
| `experiment/` | The script we used to run the sessions (play the stories, give the labels, log the times) |
| `analysis/` | The full analysis pipeline as a notebook, the script that builds it, and the script for the report figures |
| `data/` | Empty templates and a description of each data file. No participant data |
| `results/` | Result tables with group values only |
| `figures/` | The main figure of the report and a few group-level plots |
| `stimuli/` | A description of the four stories. The audio files are not shared |
| `docs/` | Notes that explain each step of the analysis and why we did it this way |

## Data and privacy

We do not share any participant data. The heart rate recordings, the questionnaire answers and the session logs are personal data, and heart rate data are biometric. Participants agreed that their data would be used for this study and handled under the GDPR and DTU rules, not that it would be published online.

For the same reason, no file in this repository has participant codes or session dates, and the figures only show group results. The `data/` folder only has empty templates, so the code can be used with new data in the same format. The `.gitignore` file blocks the data folders, so data files cannot be uploaded by mistake. If you run the notebook on real data, clear its outputs before you commit it, because they show participant level values.

## Stimuli

The four stories were adapted from film scenes, so we do not share the scripts or the audio files. `stimuli/README.md` describes how they were made.

## How to run the analysis

1. Install Python 3.12 and the packages with `pip install -r requirements.txt`.
2. Put your data in `data/`, following `data/README.md`.
3. Build and run the notebook, then make the report figure.

```
cd analysis
python build_notebook.py analysis_protocol.ipynb
jupyter nbconvert --to notebook --execute --inplace analysis_protocol.ipynb
python report_figures.py
```

The notebook writes processed tables to `data/processed/`, result tables to `results/` and figures to `figures/`. The random seeds are fixed, so the same data always give the same numbers. A full run takes about half an hour, mostly for the check of the pair model on 1,000 simulated data sets (`N_SIM` in the first cell).

## Use of AI

Generative AI tools helped with the code and the documentation in this repository, following our instructions. We reviewed all code and checked all results. The report describes this in more detail.
