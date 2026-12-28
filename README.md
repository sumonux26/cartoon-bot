# ভয়ের মানচিত্র — story channel bot

Fully automatic Bangla story channel (real, documented mysteries and ghost cases from around the world, told by one narrator over painted scenes). Runs free on GitHub Actions (`.github/workflows/cartoon.yml`, hourly check):

1. Script: ready-made episodes in `seed/` first; then Gemini (free tier) researches a case from `bh_topics.json` (or `next_topics.json`) with Google Search and writes the script.
2. Voice: Gemini TTS (free tier), one deep male narrator.
3. Pictures: one painted picture per scene from a free image service (repo secrets `CF_ACCOUNT_ID` + `CF_API_TOKEN` for Cloudflare Workers AI, or `TOGETHER_API_KEY`). Without a key only `seed/` episodes can be made.
4. `bot/bh_engine.py` renders the 16:9 episode, a 9:16 Short and the thumbnail (camera moves, rain/fog/dust, captions, original synthesized sound and music).
5. Uploads to YouTube (video, later a Short) and the Facebook Page.

When a free allowance runs out the bot stops and continues on a later run. Settings: `config.json` -> `bhoot`. Progress: `state/bhoot.json`.
Run workflow by hand: `dry` = render and store test files on the `media` release, post nothing (the episode then waits); `force` = start a new episode now / publish the waiting test episode.

The old cartoon bot (ভোলা · মিনি · টমি) code is still in `bot/` (run.py, engine.py, ...) but is no longer started.
