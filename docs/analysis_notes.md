# Analysis notes

These notes explain what the notebook in `analysis/` does, step by step, and why. They follow the same order as the notebook. The report has the short version, here there is a bit more detail.

All choices were written down in the first cell of the notebook before we compared the Human and AI labels, so the results could not push us towards one version of the analysis or another. The random seeds are fixed (`2026` for the permutations and shifts, `7` for the simulation), so the same data always give the same numbers.

## 1. Putting the data together

The session logs (one per session) and the questionnaire answers are merged by participant and position. For every row, the code checks that the story and the label are the same in both files, and that all answers are between 1 and 7. If something does not match, it stops. Pilot sessions are skipped.

In our data, all 22 participants had a complete log and questionnaire, which gives 88 ratings.

## 2. Engagement score

Six questionnaire items are worded in the negative direction ("My mind wandered…"), so they are reversed (`8 − x`): items 1, 2, 5, 6, 9 and 10. The engagement score is the mean of the 12 items. We also compute the four subscales of the questionnaire (understanding, attention, emotional engagement and narrative presence), but only to describe them, not to test them. Cronbach's α for the 12 items was 0.87.

## 3. Heart rate, from beats to segments

1. **Beat times.** The Firstbeat file gives the time between beats (RR). Adding them up gives the time of each beat from the start of the recording.
2. **Two people in one file.** Some files hold two participants. `data/participants.csv` says which part of the file belongs to whom.
3. **Artefacts.** Missed or extra beats are corrected with the Kubios method in NeuroKit2. The correction is repeated until it finds nothing new, and every corrected beat is counted.
4. **Heart rate.** Heart rate is 60 / RR (beats per minute), interpolated to 10 values per second so that everyone has values at the same time points.
5. **One segment per story.** The start time in the session log tells where each story begins in the recording. We keep the part from 60 s to 240 s after the start. The first minute is removed because, in the early sessions, people stood up just before each story, and the heart rate going back down looked the same for everyone, whatever the story.
6. **Slow trend.** A straight line trend is removed from each segment, because a slow drift that everyone shares is not caused by the story.
7. **Exclusion.** A segment is not used if more than 5% of its beats had to be corrected, or if the recording does not cover the whole story.

In our data, one recording stopped during the first story and five segments had too many corrected beats, so 79 of 88 segments from 21 participants were used.

## 4. H1, engagement

We used a linear mixed model.

```
NES ~ Label + (1 | Participant) + (1 | Story)
```

- **Label** (AI = 0, Human = 1) is the effect we want to test, and the only fixed effect.
- **Participant** has a random intercept, because some people give higher scores to everything.
- **Story** has a random intercept, because some stories are simply more engaging. It is random and not fixed because our four stories are only a sample of the stories we could have used.

Participant and Story are crossed, since everyone heard every story. statsmodels fits this as two variance components inside one group.

**Position.** The random labels were not balanced across positions (1st to 4th), so order could matter. Position is not a question of the study, so we treated it as a covariate and kept it only if it improved the model: a likelihood ratio test compares the model with and without Position (as a category, 3 df). It did not improve it (p = .23), so it is not in the final model. The model with Position is one of the sensitivity analyses and gives the same result.

We did not want to rely on one test only. The label effect was tested with a Wald z-test (REML fit), a likelihood ratio test (ML fits with and without Label) and a permutation test. In the permutation test, the labels are shuffled 5,000 times inside each participant, so everyone keeps two Human and two AI labels, and the test statistic is computed again each time. As a simple check, we also compare each participant's mean score under the two labels with a paired t-test and a Wilcoxon test.

## 5. H2a, is there synchrony at all?

For each story, we compute the Pearson correlation between the heart rate segments of every pair of listeners and average them as Fisher z. Heart rate changes slowly, so two unrelated signals can look correlated just by chance. To see what chance looks like, each listener's segment is shifted in time by a random amount (the end wraps around to the start) and the average is computed again, 5,000 times. The test only looks for synchrony above chance. The p values of the four stories are corrected with the false discovery rate (Benjamini–Hochberg).

## 6. H2b, does the label change synchrony?

Our protocol planned to give each listener one synchrony value, their mean correlation with everyone else (ISC). But the values of two listeners share the correlation between them, so they are not independent. Instead, we model the pairs directly, one row per pair of listeners of the same story. We only use the pairs in which both listeners heard the same label, both Human (HH) or both AI (AA), so that every pair has one condition. Mixed pairs are not used.

```
z ~ Label + (1 | Person) + (1 | Story)
```

- **Label** (AA = 0, HH = 1) is the effect we want to test, and the only fixed effect.
- **Person** has one random intercept per person. It enters every pair that person is part of, so the model knows that pairs which share a person are related. Some people's heart rate just tends to match others more, and this keeps one person like that from changing the result for the labels.
- **Story** has a random intercept, like in H1.

statsmodels has no ready option for this kind of model, so we built the person part of the design by hand. Before using it, we tested it on 1,000 simulated data sets with exactly our pairs, people and labels, and with values we chose ourselves. The model found those values again (`results/pair_model_simulation.csv`). The label effect is tested with the Wald test, the likelihood ratio test and 2,000 label permutations, in the same way as for H1. Because the labels change in each permutation, the HH and AA pairs are selected again from the shuffled labels every time.

## 7. Checks

- **Assumptions.** Residuals close to normal (Shapiro–Wilk), no funnel shape against the fitted values, and no collinearity, since each model has a single fixed effect. See `figures/residual_checks.png`.
- **Outliers.** Values 3 SD or more from the mean are kept, because they are not measurement errors, and the models are run again without them.
- **Sensitivity.** We repeated the analysis with other reasonable choices. For H1, Story as a fixed effect, Position as a covariate and a random slope for Label. For H2, removing 0 or 30 s instead of 60 s, cubic instead of linear interpolation, the 5% rule with Firstbeat's own flags, Story as a fixed effect, and without the outlier pairs. The tables are `results/sensitivity_h1.csv` and `results/sensitivity_h2.csv`.

## 8. Changes from the original plan

- Our protocol planned two groups with opposite labels. In the end the session script gave each person two Human and two AI labels at random, so there is no group term in the models.
- Some choices (removing the first 60 s of each story, Story as a random effect and the pair model for H2b) were made after a first look at the data of the first participants. They were fixed before the full data set was analysed.
- We planned to check the alignment of the two clocks with the stand-up step, but its time was not logged. The alignment relies on the clock times in the session log and the sensor file, which have a precision of one second.
- The protocol planned R (lme4). We used Python (statsmodels), which gives no small-sample degrees of freedom for the Wald test. This is one reason why we also used the likelihood ratio and permutation tests.

## 9. Things to keep in mind

- With 22 participants, the smallest effect we could reliably detect was about dz = 0.63. The H2b result shows that any label effect on synchrony is small, not that there is none.
- Heart rate synchrony between listeners was small, and which stories reached significance depended on the cleaning choices.
- We checked if participants believed the labels only in a sample of them, where the labels were believed.
