# Running a session

`run_session.py` is the script we used during the sessions. It plays the four stories, tells the experimenter which label to announce, and saves the times we need to line up the audio with the heart rate recording.

## What happens in a session

1. The experimenter starts the script and types the participant code.
2. The script puts the four stories in a random order and gives two of them the label HUMAN and two the label AI, also at random.
3. Before each story, the script shows the label. The experimenter reads it out loud, then presses ENTER to play the audio.
4. After each story, the participant fills in the questionnaire.
5. The script writes one row per story to a log file in `experiment/logs/`, with the label, the story, and the clock time when the audio started.

A session took about 30 minutes. Participants wore a Firstbeat Bodyguard 2 chest sensor the whole time and listened with their own headphones.

In the first sessions, participants also stood up and sat down once before each story. The idea was to have a clear marker in the heart rate data, but the exact time of this step was not logged. Standing up raised everyone's heart rate in the same way, so the analysis removes the first 60 s of every story. This step was dropped in later sessions.

## How to run it

The script needs `pygame-ce`. The easiest way is with [uv](https://docs.astral.sh/uv/), which reads the dependencies from the top of the file.

```
uv run run_session.py
```

Or install the package yourself and run it with Python.

```
pip install pygame-ce
python run_session.py
```

Put the four audio files in this folder first (see `../stimuli/README.md`). During playback, Ctrl+C opens a small menu to replay, skip or quit. The log files contain participant data, so the `logs/` folder is in `.gitignore`.
