# ভয়ের মানচিত্র — story channel bot

Fully automatic Bangla story channel (real, documented mysteries and ghost cases from around the world, told by one narrator over painted scenes). Runs free on GitHub Actions (`.github/workflows/cartoon.yml`, hourly check):

1. Script: ready-made episodes in `seed/` first; then Gemini (free tier) researches a case from `bh_topics.json` (or `next_topics.json`) with Google Search and writes a 7-8 minute script: 7 chapters x 9 scenes (about 63 scenes). A script that comes out too short is asked again / lengthened (`min_letters`).
2. Voice: Gemini TTS (free tier, about 15 calls a day), one deep male narrator. Neighbouring scenes are read in one call (`tts_letters`, about 10 calls per episode) and the take is cut back into scenes at the pauses, matched sentence by sentence. Clips are kept in `state/` as small `.ogg` files.
3. Pictures: every scene is drawn by code (`bot/bh_kit.py`: 24 places, props, silhouettes, time of day, weather, events). Old-style `seed/` episodes may still bring painted pictures.
4. `bot/bh_engine.py` renders the 16:9 episode (chapter titles, captions), a 9:16 Short and the thumbnail; `bot/bh_audio.py` makes original synthesized sound and a score that changes with each chapter.
5. Uploads to YouTube (video with a chapter list in the description, later a Short) and the Facebook Page.

When a free allowance runs out the bot stops and continues on a later run. Settings: `config.json` -> `bhoot`. Progress: `state/bhoot.json`.
Run workflow by hand: `dry` = render and store test files on the `media` release, post nothing (the episode then waits); `force` = start a new episode now / publish the waiting test episode.

The old cartoon bot (ভোলা · মিনি · টমি) code is still in `bot/` (run.py, engine.py, ...) but is no longer started.
