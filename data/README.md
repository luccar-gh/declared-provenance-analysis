# Data

This folder is empty on purpose. The participant data from our study are confidential and are not part of this repository. The `.gitignore` file makes sure that nothing you put in `data/raw/`, `data/processed/` or `data/participants.csv` gets uploaded.

If you want to run the analysis on your own data, put the files below in the same places and with the same format. The `templates/` folder has an empty version of each table with the right column names.

## Participant codes

Every participant has a code made of the letter `P`, one digit for the experimenter who ran the session, and that experimenter's session number. Codes that end with `p` are pilot sessions, and the analysis skips them.

## Files the analysis expects

### `data/raw/session_logs/P*.csv`

One file per session, written by `experiment/run_session.py`. One row per story.

| Column | What it means |
| --- | --- |
| `participant` | Participant code |
| `trial` | Position of the story in the session (1 to 4) |
| `label` | Label announced before the story, `HUMAN` or `AI` |
| `stimulus` | Audio file name. The story number is read from it (`Dialogo_1` to `Dialogo_4`) |
| `start_iso` | Clock time when the audio started, to the second |
| `start_perf_s`, `end_perf_s`, `duration_s` | Precise start, end and length of the playback |
| `status` | `done` if the story played to the end |

### `data/raw/questionnaire/questionnaire_manual.csv`

One row per participant and story, with the raw answers (1 to 7). Do not reverse any item, the code does it (items 1, 2, 5, 6, 9 and 10 are reversed). The template is `templates/questionnaire.csv`.

| Column | What it means |
| --- | --- |
| `participant_id` | Participant code |
| `position` | Position of the story in the session (1 to 4) |
| `recording` | Story number (1 to 4) |
| `label` | `Human` or `AI` (upper or lower case both work) |
| `nes_01` to `nes_12` | Answers to the 12 questionnaire items |
| `submitted_at`, `notes` | Optional |

The code checks that the story and the label match the session log for every row, and stops if they do not.

### `data/raw/heart_rate/*.csv`

The beat to beat export from Firstbeat SPORTS. The file starts with a few header lines, including `Start time: dd.mm.yyyy HH:MM:SS`, and then a table with the columns `RR;Artifact corrected RR;Raw artifact;`, one row per heartbeat (RR in milliseconds). The code uses the raw RR values and does its own artefact correction.

### `data/participants.csv`

Tells the code which heart rate file belongs to each participant. The template is `templates/participants.csv`.

| Column | What it means |
| --- | --- |
| `participant_id` | Participant code |
| `heart_rate_file` | File name in `data/raw/heart_rate/` |
| `hr_start_min`, `hr_end_min` | Only for files that hold two people. The part of the file that belongs to this participant, in minutes from the start of the recording. Leave empty if the whole file is one person |

Some of our recordings hold two participants, because the sensor kept recording while the electrodes were moved to the next person. The two time windows split the file at that change.

### `data/processed/`

Written by the notebook, not by hand. `trials.csv` has one row per participant and story, and `pairs.csv` has one row per pair of listeners of the same story.
