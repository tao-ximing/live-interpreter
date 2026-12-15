# 替我说 (speak for me) — dropped 2026-12-15, may come back

**Idea.** What I say reaches the meeting in English, in my own cloned voice,
through the meeting app's microphone. Built, tested end to end, then removed
the same day; the code is not in the tree.

**How it was built.** mic lane final → interpreter (Chinese → its translation,
English → the cleaned sentence) → `voiceclone/serve.py` (Qwen3-TTS 1.7B, ICL
clone prompt, streamed 24 kHz) → MME "Voicemeeter Input" → Voicemeeter Out B1,
picked as the meeting app's mic. Voicemeeter routing was switched through
`VoicemeeterRemote64.dll` while running and restored on Stop. Worked: B1
carried my voice saying the right English, nothing leaked into the headset.

**Why dropped.**
- Delay: the other side hears nothing until I finish the sentence, then
  ~1.6 s more (end of sentence 0.9 s, recognition + translation 0.2 s, voice
  first audio 0.26 s, MME + Voicemeeter 0.25 s). None of these shrinks
  meaningfully: a shorter end-of-sentence wait already cuts thinking pauses,
  and SAVA end-of-turn cut 33/80 sentences early.
- Voice drift: ~3–5% of sentences come out in someone else's voice (ECAPA
  similarity < 0.45 against my recordings), at any temperature, and it can't be
  detected from the first second of audio.

**Bring it back when** both exist: a fine-tuned voice (voiceclone
`docs/RESEARCH.md`, 20–40 min of recordings) and a translator that speaks
clause by clause, deciding when a Chinese prefix is complete enough to
translate. Delaying the camera (OBS) does not help: the lag is sentence length
+ 1.6 s, not a constant.

**Pitfalls for next time.** One `VoicemeeterRemote64.dll` login per process,
and read every write back before logout or it is lost. Voicemeeter's A1 must be
an existing device (Windows renames a reconnected headset "(2- …"; a missing
A1 stalls the whole engine), chosen as MME — WDM locks the headset. PortAudio
DirectSound output drops audio after ~1 s idle; MME works.
