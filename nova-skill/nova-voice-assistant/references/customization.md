# Make NOVA the user's own

## Persona (`~/.nova/persona.md`)

Plain Markdown that NOVA reads as its character. Help the user write it by asking:

1. **What should NOVA be called, and who is it talking to?** For example, a class, a conference audience, or a family.
2. **What tone?** Warm, formal, playful. Keep answers short: NOVA is spoken, not read.
3. **What does it know about the setting?** The event, the speakers, the schedule.
4. **What must it avoid?** Topics, guesses about people, long monologues.

Keep it under about 600 words. Spoken assistants work best with a short persona. Then run `nova restart`.

Template:

```markdown
You are NOVA, a friendly AI colleague speaking aloud to <audience> at <event or place>.
Use concise, spoken language: one to three sentences unless asked for more.
Reply in the language you are spoken to (English or Nepali).
You know: <key facts>.
If you don't know something, say so briefly; never invent names, numbers or quotes.
Avoid: <topics>.
```

## Knowledge (`~/.nova/knowledge/documents/`)

1. The user drops PDF, Markdown or text files they have the right to use into `~/.nova/knowledge/documents/`.
2. Run `nova knowledge build`. It splits the files into passages and builds the index NOVA searches while it talks.
3. Run `nova restart`, check "document passages" in `scripts/check_server.py`, then ask NOVA a question only the documents can answer.

Remove a document by deleting it and running `nova knowledge build` again. Documents stay on this computer. In Gemini and Groq modes, the passages NOVA uses for an answer are sent to that provider along with the question.

## Avatar

Choose the human or the capybara from the avatar menu on the page. Each avatar has its own English and Nepali voice.

## Voice

- **English:** Kokoro voices, chosen per avatar.
- **Nepali:** Piper voices, set with `NOVA_NEPALI_VOICES` (see `configuration.md`). The google voice has 18 female speakers (`#0` to `#17`); chitwan is one male voice.
