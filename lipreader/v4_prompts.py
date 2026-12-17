"""Disjoint Silent Whisper 4 calibration, development, sealed test, and mode-gap prompt packs.

Implements the recording protocol from docs/silent-whisper-4.md:
  - Pack 4 (Session A, 60 distinct silent sentences + 2 idle checks): local calibration curve (10/30/60).
  - Pack 5 (Session B, 30 new silent sentences): development set on another day/lighting to pick settings.
  - Pack 6 (Session C, 50 new silent sentences + 10 natural paragraphs): sealed holdout benchmark.
  - Pack 7 (Mode-Gap, 20 new prompts): paired voiced / whispered / silent takes for Experiment 3.

Every prompt carries an explicit `prompt_family` and `split`, and CI asserts zero normalized text
or prompt-family overlap across all v4 packs and legacy Packs 1–3.
"""

from __future__ import annotations

import random
from typing import Any


def _make_prompts(
    prefix: str,
    split: str,
    rows: list[tuple[str, str, str, str | None]],
    *,
    shuffle_seed: int | None = None,
    calibration_buckets: bool = False,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for idx, (family, category, text, note) in enumerate(rows, start=1):
        item: dict[str, Any] = {
            "id": f"{prefix}_{idx:02d}_{family}",
            "prompt_family": f"{prefix}_{family}",
            "split": split,
            "category": category,
            "text": text,
        }
        if note:
            item["note"] = note
        items.append(item)

    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(items)

    if calibration_buckets:
        speech_idx = 0
        for item in items:
            if item["text"].strip():
                speech_idx += 1
                item["calibrationBucket"] = 10 if speech_idx <= 10 else (30 if speech_idx <= 30 else 60)
            else:
                item["calibrationBucket"] = 0
    return items


# Pack 4 — Session A: 60 distinct silent sentences (ordinary desk) + 2 idle rest checks.
# Contrast pairs (e.g. push/do not push to staging) stay strictly within Session A.
_SESSION_A_ROWS: list[tuple[str, str, str, str | None]] = [
    # Everyday replies (14)
    ("a_reply_01", "Session A · Reply", "i just got back to my desk", None),
    ("a_reply_02", "Session A · Reply", "give me a quick second to check", None),
    ("a_reply_03", "Session A · Reply", "that makes total sense now", None),
    ("a_reply_04", "Session A · Reply", "let's talk about it after dinner", None),
    ("a_reply_05", "Session A · Reply", "i'll send the updated notes tonight", None),
    ("a_reply_06", "Session A · Reply", "we can wrap this up tomorrow morning", None),
    ("a_reply_07", "Session A · Reply", "sorry i missed your earlier message", None),
    ("a_reply_08", "Session A · Reply", "everything looks clean on my side", None),
    ("a_reply_09", "Session A · Reply", "could you double check the attachment", None),
    ("a_reply_10", "Session A · Reply", "i'm heading out for coffee soon", None),
    ("a_reply_11", "Session A · Reply", "please leave a comment on the doc", None),
    ("a_reply_12", "Session A · Reply", "we should keep the design simple", None),
    ("a_reply_13", "Session A · Reply", "let me test one more idea first", None),
    ("a_reply_14", "Session A · Reply", "thanks for catching that right away", None),
    # Names & places (10)
    ("a_name_01", "Session A · Names", "ask david to review the slides", None),
    ("a_name_02", "Session A · Names", "sarah booked the flight to seattle", None),
    ("a_name_03", "Session A · Names", "tell omar we moved the demo room", None),
    ("a_name_04", "Session A · Names", "priya shared the design mockup earlier", None),
    ("a_name_05", "Session A · Names", "lucas is joining from toronto today", None),
    ("a_name_06", "Session A · Names", "maya updated the spreadsheet for finance", None),
    ("a_name_07", "Session A · Names", "send the invoice to kevin before noon", None),
    ("a_name_08", "Session A · Names", "hannah will host the design critique", None),
    ("a_name_09", "Session A · Names", "forward this summary to daniel and sam", None),
    ("a_name_10", "Session A · Names", "rachel verified the shipping address already", None),
    # Dates, times & numbers (10)
    ("a_num_01", "Session A · Dates", "schedule the kickoff for october fourteenth", None),
    ("a_num_02", "Session A · Dates", "the invoice totals four hundred twenty dollars", None),
    ("a_num_03", "Session A · Dates", "change port five one seven three to five one seven four", "Speak digits clearly: five one seven three -> five one seven four"),
    ("a_num_04", "Session A · Dates", "set the reminder for nine fifteen tomorrow", None),
    ("a_num_05", "Session A · Dates", "we need twelve volunteers for the study", None),
    ("a_num_06", "Session A · Dates", "bump the timeout from thirty to ninety seconds", None),
    ("a_num_07", "Session A · Dates", "the sprint ends on november twenty second", None),
    ("a_num_08", "Session A · Dates", "only six percent of clips failed tracking", None),
    ("a_num_09", "Session A · Dates", "reserve table four for eight thirty tonight", None),
    ("a_num_10", "Session A · Dates", "keep at least two gigabytes of free space", None),
    # Coding requests & identifiers (16)
    ("a_code_01", "Session A · Coding", "add a null check before reading user id", "Speak identifier as two words: user id"),
    ("a_code_02", "Session A · Coding", "rename user underscore id to account underscore id", "Speak underscore explicitly"),
    ("a_code_03", "Session A · Coding", "run pytest on the assets module first", None),
    ("a_code_04", "Session A · Coding", "check why the webhook handler returns four zero three", None),
    ("a_code_05", "Session A · Coding", "split the parser into two small helper functions", None),
    ("a_code_06", "Session A · Coding", "cache the token response in local storage", None),
    ("a_code_07", "Session A · Coding", "remove the unused import from the sidebar file", None),
    ("a_code_08", "Session A · Coding", "sort the table rows by updated timestamp", None),
    ("a_code_09", "Session A · Coding", "format the json payload with two spaces", None),
    ("a_code_10", "Session A · Coding", "log the latency histogram after each batch", None),
    ("a_code_11", "Session A · Coding", "pin the package version inside the lockfile", None),
    ("a_code_12", "Session A · Coding", "retry the download once on a network timeout", None),
    ("a_code_13", "Session A · Coding", "export the model weights to int eight format", None),
    ("a_code_14", "Session A · Coding", "make sure the modal closes when pressing escape", None),
    ("a_code_15", "Session A · Coding", "validate the email field before submitting the form", None),
    ("a_code_16", "Session A · Coding", "compare the baseline score against the new branch", None),
    # Contrast pairs & negations — both halves strictly in Session A (10)
    ("a_contrast_staging", "Session A · Contrast", "push this release straight to staging", "Contrast pair kept inside Session A"),
    ("a_contrast_staging", "Session A · Contrast", "do not push this release to staging", "Contrast pair kept inside Session A"),
    ("a_contrast_cache", "Session A · Contrast", "delete the old cache before restarting", "Contrast pair kept inside Session A"),
    ("a_contrast_cache", "Session A · Contrast", "never delete the cache before restarting", "Contrast pair kept inside Session A"),
    ("a_contrast_mic", "Session A · Contrast", "enable the microphone during the demo", "Contrast pair kept inside Session A"),
    ("a_contrast_mic", "Session A · Contrast", "keep the microphone disabled during the demo", "Contrast pair kept inside Session A"),
    ("a_contrast_merge", "Session A · Contrast", "merge the branch once checks turn green", "Contrast pair kept inside Session A"),
    ("a_contrast_merge", "Session A · Contrast", "do not merge the branch until tomorrow", "Contrast pair kept inside Session A"),
    ("a_contrast_alert", "Session A · Contrast", "send an alert to the billing channel", "Contrast pair kept inside Session A"),
    ("a_contrast_alert", "Session A · Contrast", "do not send any alert to billing", "Contrast pair kept inside Session A"),
    # Idle negative controls (2)
    ("a_idle_01", "Session A · Idle Check", "", "Stay silent and still for ~2 seconds (false activation check)"),
    ("a_idle_02", "Session A · Idle Check", "", "Blink or glance slightly without mouthing words (~2 seconds)"),
]

# Pack 5 — Session B: 30 brand-new silent sentences (another day & lighting, dev tuning set).
_SESSION_B_ROWS: list[tuple[str, str, str, str | None]] = [
    ("b_dev_01", "Session B · Dev", "did the overnight training job finish cleanly", None),
    ("b_dev_02", "Session B · Dev", "my laptop fan gets louder under heavy load", None),
    ("b_dev_03", "Session B · Dev", "please trim the silence at both ends", None),
    ("b_dev_04", "Session B · Dev", "move the search bar above the filter tabs", None),
    ("b_dev_05", "Session B · Dev", "can we compare accuracy across three lighting angles", None),
    ("b_dev_06", "Session B · Dev", "elena noticed a typo on the pricing card", None),
    ("b_dev_07", "Session B · Dev", "the backup script runs every sunday at midnight", None),
    ("b_dev_08", "Session B · Dev", "replace the spinner with a progress percentage", None),
    ("b_dev_09", "Session B · Dev", "we should test this without touching the keyboard", None),
    ("b_dev_10", "Session B · Dev", "keep the preview window pinned near the top", None),
    ("b_dev_11", "Session B · Dev", "never overwrite the user config without a backup", None),
    ("b_dev_12", "Session B · Dev", "the latency jumped after adding the second pass", None),
    ("b_dev_13", "Session B · Dev", "ask marcus if the server certificate renewed", None),
    ("b_dev_14", "Session B · Dev", "increase the font size on mobile screens slightly", None),
    ("b_dev_15", "Session B · Dev", "verify the checksum before replacing the old binary", None),
    ("b_dev_16", "Session B · Dev", "our flight lands in chicago around six forty", None),
    ("b_dev_17", "Session B · Dev", "skip empty frames when computing the average width", None),
    ("b_dev_18", "Session B · Dev", "add keyboard navigation for the model dropdown", None),
    ("b_dev_19", "Session B · Dev", "do not commit temporary logs into version control", None),
    ("b_dev_20", "Session B · Dev", "the conference room has terrible backlight today", None),
    ("b_dev_21", "Session B · Dev", "nina asked for a fresh copy of the roadmap", None),
    ("b_dev_22", "Session B · Dev", "switch the chart axis to start at zero", None),
    ("b_dev_23", "Session B · Dev", "how many megabytes does the smaller bundle save", None),
    ("b_dev_24", "Session B · Dev", "group the recordings by speaker and calendar day", None),
    ("b_dev_25", "Session B · Dev", "update the release notes with real benchmark numbers", None),
    ("b_dev_26", "Session B · Dev", "we got nineteen exact matches on the last run", None),
    ("b_dev_27", "Session B · Dev", "save the raw crop before resizing down", None),
    ("b_dev_28", "Session B · Dev", "check whether the tray icon restores the window", None),
    ("b_dev_29", "Session B · Dev", "this desk lamp makes the shadows much softer", None),
    ("b_dev_30", "Session B · Dev", "freeze the evaluation script before starting round two", None),
]

# Pack 6 — Session C: 50 brand-new silent sentences + 10 natural paragraphs (SEALED HOLDOUT).
_SESSION_C_ROWS: list[tuple[str, str, str, str | None]] = [
    ("c_sent_01", "Session C · Sealed", "open the calendar and block thursday afternoon", None),
    ("c_sent_02", "Session C · Sealed", "the webcam lens looks slightly smudged right now", None),
    ("c_sent_03", "Session C · Sealed", "write a short reply confirming we received everything", None),
    ("c_sent_04", "Session C · Sealed", "claire is presenting the quarterly metrics next week", None),
    ("c_sent_05", "Session C · Sealed", "limit the worker pool to four background threads", None),
    ("c_sent_06", "Session C · Sealed", "can you bring an extra charging cable later", None),
    ("c_sent_07", "Session C · Sealed", "do not publish the draft until legal approves", None),
    ("c_sent_08", "Session C · Sealed", "the new keyboard feels quieter during late meetings", None),
    ("c_sent_09", "Session C · Sealed", "transfer seventy five dollars to the shared account", None),
    ("c_sent_10", "Session C · Sealed", "inspect the memory spike during long dictation sessions", None),
    ("c_sent_11", "Session C · Sealed", "tariq sent over the updated contract this morning", None),
    ("c_sent_12", "Session C · Sealed", "place the status indicator beside the profile badge", None),
    ("c_sent_13", "Session C · Sealed", "remember to lock the front door before leaving", None),
    ("c_sent_14", "Session C · Sealed", "revert the migration if any row fails validation", None),
    ("c_sent_15", "Session C · Sealed", "we need fresh coffee beans before monday arrives", None),
    ("c_sent_16", "Session C · Sealed", "measure cold startup time on a clean reboot", None),
    ("c_sent_17", "Session C · Sealed", "sophia prefers dark mode when reading long documents", None),
    ("c_sent_18", "Session C · Sealed", "never expose api keys inside client side bundles", None),
    ("c_sent_19", "Session C · Sealed", "the package arrived two days ahead of schedule", None),
    ("c_sent_20", "Session C · Sealed", "compress the archive before uploading to object storage", None),
    ("c_sent_21", "Session C · Sealed", "let's grab lunch near the train station today", None),
    ("c_sent_22", "Session C · Sealed", "align the icon grid with sixteen pixel spacing", None),
    ("c_sent_23", "Session C · Sealed", "change the default timeout to forty five seconds", None),
    ("c_sent_24", "Session C · Sealed", "benjamin fixed the broken redirect on the homepage", None),
    ("c_sent_25", "Session C · Sealed", "record the exact commit hash inside every report", None),
    ("c_sent_26", "Session C · Sealed", "the weather forecast predicts heavy rain all weekend", None),
    ("c_sent_27", "Session C · Sealed", "pause automatic downloads while connected to cellular data", None),
    ("c_sent_28", "Session C · Sealed", "check if the new driver solves the flicker", None),
    ("c_sent_29", "Session C · Sealed", "amira invited three guests to friday's showcase", None),
    ("c_sent_30", "Session C · Sealed", "avoid nested loops when scanning large index files", None),
    ("c_sent_31", "Session C · Sealed", "could you turn down the monitor brightness slightly", None),
    ("c_sent_32", "Session C · Sealed", "split the billing export by region and currency", None),
    ("c_sent_33", "Session C · Sealed", "do not restart the database during peak traffic", None),
    ("c_sent_34", "Session C · Sealed", "the train to boston departs from platform nine", None),
    ("c_sent_35", "Session C · Sealed", "capture both left and right corners of the mouth", None),
    ("c_sent_36", "Session C · Sealed", "victor uploaded the slides to the shared folder", None),
    ("c_sent_37", "Session C · Sealed", "keep the error banner visible until dismissed manually", None),
    ("c_sent_38", "Session C · Sealed", "i finished reading the second chapter last night", None),
    ("c_sent_39", "Session C · Sealed", "debounce the resize listener by two hundred milliseconds", None),
    ("c_sent_40", "Session C · Sealed", "compare the old tokenizer against the updated vocabulary", None),
    ("c_sent_41", "Session C · Sealed", "please water the plants near the kitchen window", None),
    ("c_sent_42", "Session C · Sealed", "route health check requests directly to port eight thousand", None),
    ("c_sent_43", "Session C · Sealed", "laura volunteered to coordinate the usability interviews", None),
    ("c_sent_44", "Session C · Sealed", "never store raw passwords anywhere in plain text", None),
    ("c_sent_45", "Session C · Sealed", "the battery still holds eighty percent after work", None),
    ("c_sent_46", "Session C · Sealed", "highlight uncertain words with a subtle underline", None),
    ("c_sent_47", "Session C · Sealed", "send a quick reminder an hour before kickoff", None),
    ("c_sent_48", "Session C · Sealed", "the audio stream stays completely closed in silent mode", None),
    ("c_sent_49", "Session C · Sealed", "owen tested the installer on a brand new laptop", None),
    ("c_sent_50", "Session C · Sealed", "archive old experiments once we publish the final table", None),
    # 10 natural multi-clause paragraphs (sealed holdout)
    (
        "c_para_01",
        "Session C · Paragraph",
        "hey team i just finished reviewing the latest prototype and the overall flow feels much smoother than last week. before we ship it to beta testers let's tighten up the onboarding copy and verify the download progress bar on a slower connection.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_02",
        "Session C · Paragraph",
        "can you open the payment service module and trace why duplicate webhooks are triggering twice when the network retries. add an idempotency key check backed by the database and write a regression test covering concurrent requests.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_03",
        "Session C · Paragraph",
        "hi mom i made it back home safely and unpacked everything from the trip. i'll call you tomorrow evening around seven after i catch up on a few work emails and cook something simple for dinner.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_04",
        "Session C · Paragraph",
        "when we run the next evaluation round make sure every speaker stays strictly in a single split and never appears in both training and validation. log exact sentence accuracy alongside word error rate so we can see real editing effort.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_05",
        "Session C · Paragraph",
        "please look at the frontend build pipeline because the bundle grew by almost forty percent after yesterday's icon library upgrade. check whether tree shaking is working properly and remove any unused assets from the production build.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_06",
        "Session C · Paragraph",
        "thanks everyone for joining the design sync on short notice. we decided to keep the floating bar compact at the top of the screen and move advanced model controls into the sidebar menu where they stay out of the way.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_07",
        "Session C · Paragraph",
        "for the customer support ticket about missing exports check the server logs from tuesday morning between ten and eleven. if the background queue stalled during deployment restart the worker and notify the account owner right away.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_08",
        "Session C · Paragraph",
        "i'm working from a quiet library table right now so i cannot speak out loud on a call. send your questions in the chat thread instead and i'll reply with the updated architecture diagram in ten minutes.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_09",
        "Session C · Paragraph",
        "before merging the camera refactor test what happens when a user unplugs their external webcam halfway through a session. the app should recover cleanly without freezing the interface or losing the paragraph already drafted.",
        "Natural multi-clause paragraph (sealed test)",
    ),
    (
        "c_para_10",
        "Session C · Paragraph",
        "next friday we are running a small usability study with five new participants using ordinary laptops in normal room lighting. prepare a clean checklist for setup time, task completion, and how many words each person had to fix manually.",
        "Natural multi-clause paragraph (sealed test)",
    ),
]

# Pack 7 — Mode-Gap Paired Collection: 20 fresh prompts (record each voiced, whispered, and silent).
_MODE_GAP_ROWS: list[tuple[str, str, str, str | None]] = [
    ("mg_01", "Mode Gap · Paired", "pack my red jacket for the trip", "Record 3 takes: voiced, whispered, silent"),
    ("mg_02", "Mode Gap · Paired", "blue waves crash along the rocky shore", "Record 3 takes: voiced, whispered, silent"),
    ("mg_03", "Mode Gap · Paired", "five bright lamps lit the narrow hallway", "Record 3 takes: voiced, whispered, silent"),
    ("mg_04", "Mode Gap · Paired", "turn off the stove before going upstairs", "Record 3 takes: voiced, whispered, silent"),
    ("mg_05", "Mode Gap · Paired", "she wrote a clear summary for the client", "Record 3 takes: voiced, whispered, silent"),
    ("mg_06", "Mode Gap · Paired", "the green notebook sits beside the keyboard", "Record 3 takes: voiced, whispered, silent"),
    ("mg_07", "Mode Gap · Paired", "check both mirrors before changing lanes quickly", "Record 3 takes: voiced, whispered, silent"),
    ("mg_08", "Mode Gap · Paired", "warm bread smells wonderful in the morning", "Record 3 takes: voiced, whispered, silent"),
    ("mg_09", "Mode Gap · Paired", "we parked near the north entrance gate", "Record 3 takes: voiced, whispered, silent"),
    ("mg_10", "Mode Gap · Paired", "please lower the volume on the speakers", "Record 3 takes: voiced, whispered, silent"),
    ("mg_11", "Mode Gap · Paired", "their puppy chased the yellow ball outside", "Record 3 takes: voiced, whispered, silent"),
    ("mg_12", "Mode Gap · Paired", "grab a clean mug from the top shelf", "Record 3 takes: voiced, whispered, silent"),
    ("mg_13", "Mode Gap · Paired", "the silver watch stopped right at noon", "Record 3 takes: voiced, whispered, silent"),
    ("mg_14", "Mode Gap · Paired", "fold the laundry while the movie plays", "Record 3 takes: voiced, whispered, silent"),
    ("mg_15", "Mode Gap · Paired", "our neighbor planted roses along the fence", "Record 3 takes: voiced, whispered, silent"),
    ("mg_16", "Mode Gap · Paired", "push the heavy chair closer to the table", "Record 3 takes: voiced, whispered, silent"),
    ("mg_17", "Mode Gap · Paired", "read the short instructions on the label", "Record 3 takes: voiced, whispered, silent"),
    ("mg_18", "Mode Gap · Paired", "fresh snow covered the quiet mountain trail", "Record 3 takes: voiced, whispered, silent"),
    ("mg_19", "Mode Gap · Paired", "bring two pens and a blank folder", "Record 3 takes: voiced, whispered, silent"),
    ("mg_20", "Mode Gap · Paired", "the evening train arrived right on time", "Record 3 takes: voiced, whispered, silent"),
]

V4_SESSION_A_PROMPTS = _make_prompts(
    "v4a", "v4_session_a", _SESSION_A_ROWS, shuffle_seed=20261216, calibration_buckets=True
)
V4_SESSION_B_PROMPTS = _make_prompts("v4b", "v4_session_b", _SESSION_B_ROWS)
V4_SESSION_C_PROMPTS = _make_prompts("v4c", "v4_session_c_sealed", _SESSION_C_ROWS)
V4_MODE_GAP_PROMPTS = _make_prompts("v4m", "v4_mode_gap", _MODE_GAP_ROWS)

V4_PACK_META: dict[int, dict[str, Any]] = {
    4: {
        "name": "v4 Session A · Calibration (60 Silent)",
        "split": "v4_session_a",
        "description": "60 distinct silent sentences + 2 idle checks (10/30/60 calibration curve, mic OFF).",
    },
    5: {
        "name": "v4 Session B · Dev Tuning (30 Silent)",
        "split": "v4_session_b",
        "description": "30 brand-new silent sentences on another day/lighting to pick v4 settings (mic OFF).",
    },
    6: {
        "name": "v4 Session C · Sealed Holdout (60 Silent)",
        "split": "v4_session_c_sealed",
        "description": "50 new silent sentences + 10 natural paragraphs. Sealed test — never train or tune on this!",
    },
    7: {
        "name": "v4 Mode-Gap · Paired (20 Prompts × 3 Modes)",
        "split": "v4_mode_gap",
        "description": "20 prompts to record voiced, whispered, and silent to measure & align the mode gap.",
    },
}
