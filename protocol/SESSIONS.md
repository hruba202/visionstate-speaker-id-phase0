# Phase 0 recording sessions

## English

Obtain consent and keep each participant's real name privately. Use household
labels P1–P3 and guest G1. Keep recordings, sidecars and logs on local disk
outside git. Log codec gain and stream gain and keep them stable within a file.

1. Pause the VisionState sound sensor that uses this node. Enable the stream
   and unmute the mic. Record one person, device and condition per file.
2. Start at 2 m in a quiet room with a normal voice. Aim for roughly 30
   utterances per selected cell wherever feasible. Extend to 0.5 m and 4 m,
   TV and music, and a quiet voice. Count planned, recorded and excluded trials.
3. Record Okay Nabu alone and followed by a short Czech command such as
   “Kolik je hodin?”. Vary commands and leave a few seconds between turns.
   Note that Czech speakers are saying an English wake phrase.
4. Repeat with device and HA wake-word detection. Use pause on for B1 and
   pause off for command data. Mark only the human command and exclude the reply.
5. On day 1, use separate files for enrollment and development. On day 2,
   record held-out files at a different time. Record G1 on both days.
   G1 is never enrolled. An optional child cohort needs parental consent
   and separate labeling.
6. Run the quiet-room test with the mic unmuted. Record mute, echo with
   announcements/music and follow-ups without a wake word separately.

The manifest uses a local WAV path, which can be relative to the manifest.
Use the annotation template to add one `b1` row per confirmed wake pause
with its `run_id` from the zeros CSV. Use `command` rows with WAV-relative
start/end seconds for the human command. Energy VAD trims labeled commands.
Add source URL and license for every public sanity recording.

In HA, open the assigned Assist pipeline's debug view and select the turn.
Copy wake-word, STT start/end and intent-start timestamps with their timezones.
For publish latency use the delta from a locally timestamped test MQTT
publish to the corresponding entity's `last_updated` on synchronized clocks.
Leave it blank until measured.

## Česky

1. Vyžádej si souhlas každého účastníka. Jména a souhlasy si ulož zvlášť.
   Používej P1–P3 a G1. Nahrávky nech lokálně mimo git. Zapiš zesílení
   kodeku i streamu a během jednoho souboru je neměň.
2. Ve VisionState pozastav zvukový senzor používající panel. Zapni stream
   a odtlum mikrofon. Jeden soubor patří jednomu mluvčímu, zařízení a jedné
   kombinaci podmínek.
3. Začni na 2 m v tichu normálním hlasem. Říkej „Okay Nabu“ samotné i
   s krátkým českým příkazem. Střídej příkazy a mezi pokusy nech pár sekund.
   V proveditelných kombinacích míř přibližně na 30 pokusů.
4. Zopakuj v režimech On device a In Home Assistant. Pro B1 zapni pauzu.
   Pro záznam příkazu ji vypni a vyznač lidskou řeč bez odpovědi panelu.
   Postupně přidej 0,5 m, 4 m, TV, hudbu a tichý hlas.
5. První den rozděl soubory na zápis hlasů a ladění prahů. Druhý den
   pořiď testovací soubory v jinou denní dobu. Host G1 se měří oba dny
   a jeho hlas se nezapisuje mezi známé. Děti případně měř zvlášť a se
   souhlasem rodičů.
6. Test ticha, ztlumení, ozvěnu a navazující dotazy bez fráze eviduj zvlášť.
   Do anotací B1 uveď číslo potvrzené pauzy z CSV a logu. Pro příkazy
   zapiš začátek a konec v sekundách od začátku WAV.
7. V ladicím zobrazení pipeline Assist otevři odpovídající pokus a do CSV
   opiš dodané časové značky včetně časové zóny. Pokud nemáš změřenou
   prodlevu publikace do HA, nech políčko prázdné.
