# Cartoon Bot — ভোলা · মিনি · টমি

Fully automatic Bangla educational cartoon channel. Runs free on GitHub Actions:

1. Gemini (free tier) writes a new episode script from `topics.json`.
2. Gemini TTS (free tier) voices Bhola, Mini and Tommy. When the free quota runs out the bot stops and resumes on the next run.
3. `bot/engine.py` animates the layered puppets in 5 locations (walk-ins, gestures, lip sync, camera shots, subtitles, music) → 16:9 episode + 9:16 Short + thumbnail.
4. Uploads to YouTube (video + Short) and a Facebook Page (video + Reel).

Setup: add repo secrets `GEMINI_API_KEY`, `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN`, `FB_PAGE_ID`, `FB_PAGE_TOKEN`, then run the workflow once from the Actions tab.
Settings: `config.json`. Progress is saved in `state/`.
