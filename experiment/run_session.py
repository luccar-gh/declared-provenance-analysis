    #!/usr/bin/env python3
# /// script
# requires-python = ">=3.14"
# dependencies = ["pygame-ce>=2.5.8"]
# ///
# ^ Inline dependencies (PEP 723): run with `uv run script.py`.
#   uv reads this header, builds an isolated cached environment on the fly,
#   and runs on Python 3.14 -- no project .venv to create or manage.
#   (pygame-ce is a drop-in for pygame; the import name stays `pygame`.)
# =====================================================================
# Stimulus runner -- DTU cognitive-science experiment
# Declared Provenance (Human vs AI) & cardiac ISC
#
# What it does
#   * Finds every audio file in this folder (the 4 stimuli).
#   * Plays them ONE AT A TIME in a RANDOM order, each track exactly
#     once per participant (random permutation, no replacement).
#   * Waits for the OPERATOR to press ENTER before every track, so you
#     can settle the participant, announce the Human/AI label, and check
#     the heart rate sensor between trials.
#   * Logs the exact start/stop time of every track to a CSV so the
#     audio can be aligned with the heart-rate recording offline.
#
# Within-subjects design: every participant gets two HUMAN and two AI
# labels in a random order, printed for you to announce. The audio
# content is the same whatever the label.
#
# Controls
#   ENTER  -> start the next (or current) track
#   during playback:  Ctrl+C  -> stop this track and choose
#                                 [r]eplay / [s]kip / [q]uit
#
# Requires:  pygame   (pip install pygame)
# Run:       python script.py
# =====================================================================

import csv
import os
import random
import sys
import time
from datetime import datetime

# ----------------------------- config --------------------------------
AUDIO_EXTS   = (".mp3", ".wav", ".ogg", ".flac", ".m4a")
AUDIO_DIR    = os.path.dirname(os.path.abspath(__file__))  # this folder
LOG_DIR      = os.path.join(AUDIO_DIR, "logs")
ASSIGN_LABEL = True      # print a random Human/AI label each trial
SHOW_STANDUP = True      # remind the operator about the stand-up sync marker
RANDOM_SEED  = None      # set an int for a reproducible order; None = fresh
LABELS       = ("HUMAN", "AI")
# ---------------------------------------------------------------------


def find_audio(folder):
    """Return a sorted list of audio files in *folder*."""
    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(AUDIO_EXTS)
    ]
    return sorted(files)


def balanced_labels(n, rng):
    """A shuffled list of n labels, as balanced across HUMAN/AI as possible."""
    half = n // 2
    labels = [LABELS[0]] * half + [LABELS[1]] * (n - half)
    rng.shuffle(labels)
    return labels


def wait_enter(prompt):
    """Block until the operator presses ENTER. Returns False on quit."""
    try:
        resp = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return resp != "q"


def play_track(mixer, path):
    """Play one file to the end. Returns 'done', 'replay', 'skip' or 'quit'."""
    mixer.music.load(path)
    mixer.music.play()
    try:
        while mixer.music.get_busy():
            time.sleep(0.1)
        return "done"
    except KeyboardInterrupt:
        mixer.music.stop()
        print("\n  [paused] ", end="")
        choice = input("[r]eplay / [s]kip / [q]uit ? ").strip().lower()
        if choice.startswith("r"):
            return "replay"
        if choice.startswith("q"):
            return "quit"
        return "skip"


def main():
    # --- audio files --------------------------------------------------
    tracks = find_audio(AUDIO_DIR)
    if not tracks:
        print(f"No audio files found in:\n  {AUDIO_DIR}")
        sys.exit(1)

    # --- participant id + randomised order ----------------------------
    pid = input("Participant ID (e.g. P01): ").strip() or "anon"
    rng = random.Random(RANDOM_SEED)
    order = tracks[:]
    rng.shuffle(order)                               # no replacement
    labels = balanced_labels(len(order), rng) if ASSIGN_LABEL else [""] * len(order)

    # --- log file -----------------------------------------------------
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"{pid}_{stamp}.csv")
    log_f = open(log_path, "w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["participant", "trial", "label", "stimulus",
                  "start_iso", "start_perf_s", "end_perf_s",
                  "duration_s", "status"])

    # --- audio engine -------------------------------------------------
    import pygame
    pygame.mixer.init()

    print("\n" + "=" * 60)
    print(f"Participant : {pid}")
    print(f"Tracks      : {len(order)} (random order, each once)")
    print(f"Log file    : {log_path}")
    print("=" * 60)
    print("ENTER = start next track   |   Ctrl+C during a track = menu")
    print("Type 'q' at a prompt to quit early.\n")

    # --- trial loop ---------------------------------------------------
    for i, path in enumerate(order, start=1):
        name = os.path.basename(path)
        label = labels[i - 1]
        print("-" * 60)
        header = f"TRIAL {i}/{len(order)}"
        if label:
            header += f"   ->  announce source: **{label}**"
        print(header)
        print(f"  stimulus: {name}")
        if SHOW_STANDUP:
            print("  reminder: do the STAND-UP sync marker, then check the heart rate signal.")

        if not wait_enter("  Press ENTER to play (or 'q' to quit)... "):
            print("\nStopped by operator.")
            break

        # play (with replay support)
        while True:
            start_iso = datetime.now().isoformat(timespec="seconds")
            t0 = time.perf_counter()
            print(f"  >> playing... ({start_iso})")
            status = play_track(pygame.mixer, path)
            t1 = time.perf_counter()
            log.writerow([pid, i, label, name, start_iso,
                          f"{t0:.3f}", f"{t1:.3f}", f"{t1 - t0:.3f}", status])
            log_f.flush()
            if status == "replay":
                print("  (replaying)")
                continue
            break

        if status == "quit":
            print("\nStopped by operator.")
            break
        print(f"  done ({status}).")

    # --- cleanup ------------------------------------------------------
    pygame.mixer.quit()
    log_f.close()
    print("\n" + "=" * 60)
    print(f"Session finished. Log saved to:\n  {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
