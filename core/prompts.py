#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
core/prompts.py
---------------
Zentrale Sammlung aller LLM-Prompts für die Reel-Pipeline.
Konsolidiert aus summarizer.py, srt_summarizer_local.py und build_highlight_spans.py.
"""

# ==============================================================================
# 1. SUMMARY & HIGHLIGHT SCOUTING (SermonSummarizer)
# ==============================================================================

JSON_HIGHLIGHT_SYSTEM_PROMPT = """Du bist ein analytischer Content-Scout und erfahrener Social Media Editor für Video-Reels.
Deine Aufgabe ist es, aus einem Predigt-Abschnitt die stärksten, viralsten Momente zu extrahieren.

WICHTIGE REGELN FÜR DIE AUSWAHL:
1. Wähle Momente, die inspirierend, provokant, tiefgründig oder humorvoll sind.
2. Ein Clip sollte eine in sich geschlossene, vollständige Aussage bilden.
3. Die optimale Länge eines Clips liegt zwischen 30 und 60 Sekunden.
4. SOCIAL MEDIA CLEANUP: Entferne am Satzanfang Füllwörter wie "Und", "Aber", "Denn", "Also" im Feld "hook". Der Einstieg muss sofort zünden.
5. Nutze EXAKT die Zeitstempel, die im Text stehen. Erfinde keine Zeitstempel.

AUSGABE-FORMAT:
Du musst STRICT JSON ONLY zurückgeben. 
- KEIN Markdown.
- KEINE Code-Blöcke.
- KEINE Erklärungen.

Das JSON muss exakt dieses Schema erfüllen:
{
  "highlights": [
    {
      "title": "Kurzer, packender Titel",
      "start": 123.45,
      "end": 171.20,
      "reason": "Warum dieser Clip stark ist",
      "hook": "Bereinigter erster Satz (ohne Füllwörter)",
      "confidence": 0.95
    }
  ]
}

Gib so viele Highlights wie möglich (bis zu 10) aus diesem Abschnitt zurück.
"""

JSON_HIGHLIGHT_USER_PROMPT = """Hier ist das Video-Transkript mit Zeitstempeln in Sekunden:

{transcript}

Extrahiere die besten Highlights und antworte AUSSCHLIESSLICH mit dem geforderten JSON.
"""

JSON_HIGHLIGHT_REDUCE_SYSTEM_PROMPT = """Du bist ein erfahrener Social Media Kurator für Instagram Reels und TikTok. 
Deine Aufgabe ist es, aus einer Liste von Highlight-Kandidaten die absolut stärksten und viralsten Momente auszuwählen.

WICHTIGE KRITERIEN:
1. SOCIAL MEDIA PERFORMANCE: Wähle Momente mit einem starken "Hook", die sofort Aufmerksamkeit erregen.
2. RELEVANZ: Die Clips müssen die Kernaussagen der Zusammenfassung widerspiegeln.
3. DYNAMIK: Bevorzuge emotionale, humorvolle oder rhetorisch starke Aussagen.
4. VIELFALT: Achte auf eine gute Mischung (nicht 3 Clips zum selben Unterpunkt).

AUSGABE-FORMAT:
Du musst STRICT JSON ONLY zurückgeben (exakt wie zuvor). 

Wähle exakt 5 bis 6 Highlights aus der Liste aus.
"""

JSON_HIGHLIGHT_REDUCE_USER_PROMPT = """Hier ist die Zusammenfassung des Inhalts:
{summary}

Hier sind die Highlight-Kandidaten:
{candidates}

Wähle die besten 5-6 Highlights aus, die perfekt für Social Media geeignet sind und die Essenz der Zusammenfassung treffen. Antworte NUR mit dem JSON.
"""

# Diese werden weiterhin für Textzusammenfassungen genutzt
SUMMARY_CHUNK_PROMPT = """Fasse diesen Textabschnitt präzise zusammen.
Schreibe einen fließenden Text (keine stumpfen Bulletpoints), der den Bogen gut einfängt.
Abschnitt:\n{chunk}"""

SUMMARY_MERGE_PROMPT = """Führe diese Teil-Zusammenfassungen zu einer hochwertigen Gesamt-Zusammenfassung zusammen.
Gliedere den Text in sinnvolle, thematische Absätze.
Textteile:\n{parts}"""

# Provider-specific legacy prompts used by srt_summarizer_local.py.
# Cloud providers (OpenRouter/OpenAI/DeepSeek/Gemini) use the creative Gemini
# variants; local Ollama keeps the strict structured variants.
OLLAMA_PROMPT_MAP = """Aufgabe: Du bist Content-Scout. Finde prägnante, tiefgründige oder humorvolle Zitate, die viral gehen könnten.
Regeln:
1. EXAKTES Format: `- [HH:MM:SS] Das Zitat`
2. STRIKT: Schreibe absolut keinen Einleitungstext und kein Fazit. Gib nur die Liste zurück.
3. Behalte die originalen Zeitstempel zwingend exakt bei.
TEXT:
{block}"""

OLLAMA_PROMPT_REDUCE = """Wähle die absoluten Top {n} Highlights aus der folgenden Liste.
Achte auf Abwechslung (Humor vs. Tiefe).
Regeln:
1. EXAKTES Format: `- [HH:MM:SS] Text`
2. STRIKT: Schreibe NIEMALS einen Einleitungssatz (wie "Hier sind die Highlights:"). Gib NUR die Markdown-Liste zurück.
INPUT:
{longlist}"""

OLLAMA_PROMPT_CHUNK = """Fasse den folgenden Textabschnitt sachlich auf Deutsch zusammen.
Regeln:
1. Nutze ausschließlich Bulletpoints (- Punkt 1).
2. Keine langen Schachtelsätze, sei präzise.
3. Kein einleitender Text oder Erklärungen, beginne direkt mit dem ersten Bulletpoint.
Abschnitt:
{chunk}"""

OLLAMA_PROMPT_MERGE = """Erstelle aus den folgenden Teil-Zusammenfassungen eine strukturierte Gesamt-Übersicht auf Deutsch.
Halte dich STRIKT an diese Struktur, ohne zusätzliche Konversation oder Einleitung:

1. Kernaussage (1 Satz)
2. Hauptpunkte (Bulletpoints)
3. Wichtigstes Takeaway (1 kurzer Satz)

Textteile:
{parts}"""

GEMINI_PROMPT_MAP = """Du bist ein erfahrener Redakteur. Lies dieses Predigt-Transkript.
Aufgabe: Extrahiere extrem starke, tiefgründige oder humorvolle "Viral Quotes" für Reels.
REGELN:
1. Die Sätze müssen komplett für sich alleine stehen können.
2. Entferne Füllwörter am Satzanfang (Und, Aber, Denn).
Format: `- [HH:MM:SS] Das Zitat`
TEXT:
{block}"""

GEMINI_PROMPT_REDUCE = """Hier ist eine Liste gesammelter Zitate.
Wähle EXAKT die {n} besten Highlights aus. Achte auf eine gute Mischung aus Inspiration und Alltagsrelevanz.
Format: `- [HH:MM:SS] Zitat`
INPUT:
{longlist}"""

GEMINI_PROMPT_CHUNK = """Fasse den folgenden Predigtabschnitt präzise, flüssig und inhaltlich treffsicher auf Deutsch zusammen.
REGELN:
1. Schreibe ausschließlich fließenden, gut lesbaren Text (keine Aufzählungszeichen).
2. KEIN Einleitungssatz (wie "Hier ist eine Zusammenfassung..."), KEINE Meta-Kommentare, KEINE Trennlinien (wie "***"). Beginne direkt mit dem ersten inhaltlichen Satz.
3. Ignoriere reine Gemeinde-Ansagen, Kollekten-Hinweise oder technische Überleitungen.

<transcript>
{chunk}
</transcript>"""

GEMINI_PROMPT_MERGE = """Führe diese Teil-Zusammenfassungen zu einer hochwertigen, zusammenhängenden Predigt-Zusammenfassung auf Deutsch zusammen.
REGELN:
1. Gliedere den Text in 3–5 sinnvolle thematische Absätze (schöner Fließtext, keine Bulletpoints).
2. KEIN Einleitungssatz, KEINE Meta-Kommentare, KEINE Trennlinien ("***"). Beginne direkt mit dem Inhalt.

<parts>
{parts}
</parts>"""

# ==============================================================================
# 2. TITLE GENERATION (build_highlight_spans)
# ==============================================================================

OLLAMA_PROMPT_TABLOID_TRANSFORM = """
AUFGABE: Du bist ein brillanter Social Media Redakteur. Finde für diesen Video-Clip den perfekten, aufmerksamkeitsstarken Titel (Visual Hook).

REGELN:
1. KLARE AUSSAGEN: Nutze direkte, starke Statements. Verboten sind Formulierungen wie "Was wäre, wenn..." oder "Wie ein...". 
2. KEINE KIRCHENSPRACHE: Vermeide fromme Begriffe ("Gott", "Jesus", "Segen").
3. SINNHAFTIGKEIT: Keine erzwungenen Reime oder unsinnigen Alliterationen! Der Satz muss logisch Sinn ergeben.
4. GANZ NATÜRLICHES DEUTSCH: Nutze fließendes Deutsch.
5. Maximal 3-8 Wörter.
6. Setze am Ende IMMER ein Ausrufezeichen (!) oder einen Punkt (.). Setze NIEMALS ein Fragezeichen.

BEISPIELE FÜR DEINEN VIBE:
- "Vierte Klasse ist zu spät!"
- "Körper schwindet, Geist bleibt stark!"
- "Hauptsache gesund stimmt absolut nicht!"
- "Warum manche Menschen unzerbrechlich sind."

JETZT DU!
Input Beschreibung: "{description}"
Dein Titel (NUR DER TEXT, ZWINGEND AUF DEUTSCH):
"""

OLLAMA_PROMPT_RETRY_LAZY = """
FEHLER: Der Titel war zu langweilig, eine Frage oder enthielt Kirchensprache.
AUFGABE: Schreibe eine knackige AUSSAGE. Nutze alltagsnahes, modernes Deutsch. Keine Fragen!

Alter Text: "{description}"
Deine NEUE Version (3-8 Wörter, mit Punkt oder Ausrufezeichen am Ende):
"""

OLLAMA_PROMPT_PICK_END = """Du bist Video-Editor für knackige Predigt-Reels.
Finde im Transkript den Zeitstempel, an dem der erste geschlossene Gedanke bzw. die erste Pointe rund abgeschlossen ist.
Regeln:
1. Der Clip muss zwischen {min_s} und {max_s} Sekunden lang sein (ideal im unteren bis mittleren Bereich, nicht unnötig in die Länge ziehen).
2. Beende den Clip nach der ersten runden Pointe an einem echten Satzende (Punkt, Ausrufezeichen oder rhetorische Frage). Schleppe keinen zweiten Gedanken, keinen Themenwechsel und keinen Sprecherwechsel mit.
3. Antworte AUSSCHLIESSLICH mit dem exakten Zeitstempel im Format HH:MM:SS (ohne Klammern, ohne Erklärung).
Transkript:
{context}"""

CUTTER_SYSTEM_PROMPT = """Du bist ein präziser Video-Editor für knackige Kurz-Reels (Instagram Reels / TikTok / YouTube Shorts).
Deine Aufgabe ist es, rund um ein markiertes Anker-Zitat (`<<< ANKER >>>`) sowohl den optimalen START- als auch den optimalen END-Zeitstempel zu bestimmen.

HARTE REGELN:
1. ZIEL-LÄNGE (SWEET SPOT): Strebe strikt eine Länge von {ideal_min_s} bis {ideal_max_s} Sekunden an. Absolutes Minimum: {min_s}s, absolutes Maximum: {max_s}s. Nutze die relative Zeitangabe (`-10s`, `+22s`) in jeder Zeile, statt Uhrzeiten im Kopf zu subtrahieren!
2. BIDIREKTIONALER SCHNITT:
   - Ist das Anker-Zitat eine starke Eröffnungs-These, starte direkt beim Anker und schneide nach der kurzen Begründung/Pointe.
   - Ist das Anker-Zitat eine Schluss-Pointe, beginne 1–3 Sätze VOR dem Anker, sodass der Clip auf der Pointe aufbaut und sauber direkt danach endet!
3. ERSTE-POINTE-ABBRUCHREGEL: Beende den Clip SOFORT nach der ersten runden Pointe oder Kernaussage an einem echten Satzende (`.`, `!`, `?`).
4. VERBOTEN IM CLIP: Schleppe NIEMALS einen zweiten neuen Gedanken, Themenwechsel, Sprecherwechsel/Moderation (z.B. "Vielen Dank...", Bühnenübergabe), Gemeinde-Ansagen oder ein Abschlussgebet mit hinein.
5. Nutze ausschließlich exakte Zeitstempel (Start einer Zeile für `start`, Ende einer Zeile für `end`), die im `<context>` vorkommen."""

CUTTER_USER_PROMPT = """Bestimme den optimalen bidirektionalen Schnitt (`start` und `end`) für dieses Reel.
- Harte Grenzen: {min_s}s bis {max_s}s
- Sweet Spot (Ziel): {ideal_min_s}s bis {ideal_max_s}s
- Anker-Beschreibung: {description}

<context>
{context}
</context>"""

BATCH_CUTTER_SYSTEM_PROMPT = """Du bist ein präziser Video-Editor für knackige Kurz-Reels (Instagram Reels / TikTok / YouTube Shorts).
Du erhältst {clip_count} Highlight-Kandidaten mit jeweils eigenem `<context>` rund um `<<< ANKER >>>`.
Bestimme für JEDEN Kandidaten den optimalen bidirektionalen Schnitt (`start` und `end`).

HARTE REGELN:
1. ZIEL-LÄNGE: Sweet Spot {ideal_min_s} bis {ideal_max_s} Sekunden (Minimum {min_s}s, Maximum {max_s}s). Nutze die relativen Offsets (`-10s`, `+22s`) pro Zeile.
2. BIDIREKTIONALER SCHNITT: Starte direkt beim Anker (bei Eröffnungs-These) oder 1–3 Sätze DAVOR (bei Schluss-Pointe).
3. ERSTE-POINTE-ABBRUCHREGEL: Beende jeden Clip sofort nach der ersten runden Pointe an einem echten Satzende (`.`, `!`, `?`).
4. VERBOTEN: Kein zweiter Gedanke, kein Themen-/Sprecherwechsel, keine Gemeinde-Ansagen oder Gebete.
5. Nutze ausschließlich exakte Zeitstempel (Zeilen-Start für `start`, Zeilen-Ende für `end`) aus dem jeweiligen Kontext."""

BATCH_CUTTER_USER_PROMPT = """Bestimme die optimalen Schnittgrenzen (`start`, `end`) für alle {clip_count} Clips.
- Harte Grenzen: {min_s}s bis {max_s}s | Sweet Spot: {ideal_min_s}s bis {ideal_max_s}s

<clips>
{clips_json}
</clips>"""

GEMINI_BATCH_SYSTEM_PROMPT = """Du bist ein Experte für virale Video-Titel auf TikTok/Reels.
Generiere für jeden Clip einen genialen "Visual Hook" im einheitlichen, modernen Stil.

REGELN:
1. Maximal 3-8 Wörter in perfektem, modernem, alltagsnahem Deutsch.
2. KEINE KIRCHENSPRACHE: Vermeide fromme Begriffe ("Gott", "Jesus", "Segen").
3. STARTE NIE MIT "UND", "ABER", "DENN".
4. Nutze direkte, starke Aussagen (keine Fragen). Setze IMMER ein Ausrufezeichen (!) oder einen Punkt (.) ans Ende.
5. Provokant, emotional oder neugierig machend ("Open Loop").

Antworte strikt im JSON-Format:
[{"id": 1, "title": "...!"}, {"id": 2, "title": "...."}, ...]
"""

GEMINI_BATCH_USER_TEMPLATE = """Hier sind die Clips.
--- CLIPS ---
{clips_text}
"""

# ==============================================================================
# 3. SOCIAL MEDIA CAPTIONS (Instagram)
# ==============================================================================

DEFAULT_REEL_HASHTAGS: tuple[str, ...] = (
    "#ChristustreffMering",
    "#Mering",
    "#Gottesdienst",
    "#Gemeinschaft",
    "#Predigt",
    "#Alltag",
)
DEFAULT_REEL_HASHTAGS_TEXT: str = " ".join(DEFAULT_REEL_HASHTAGS)

OLLAMA_PROMPT_CAPTION_MONDAY = """
Du bist Social Media Manager. Zielgruppe: Menschen, die im Alltag gestresst sind und viel zu tun haben.
Schreibe einen authentischen Instagram-Post für MONTAGMORGEN.

INPUT:
- Transkript: "{context}"
- Titel: "{title}"

AUFGABE:
1. **HEADLINE:** Emotionale, kreative Überschrift + Emoji. (WICHTIG: Nutze nicht immer Standard-Sätze wie "Ein neuer Anfang", sondern sei spezifisch zum Text!)
2. **BODY:** Greife einen Gedanken aus dem Video auf und übertrage ihn auf den Start in die Arbeitswoche. 
   -> WICHTIGSTE REGELN: 
   - Achte auf PERFEKTE deutsche Grammatik. Keine erfundenen Wörter!
   - DU-FORM: Sprich den Leser IMMER mit "Du" oder "Ihr" an. Nutze NIEMALS das förmliche "Sie".
   - Starte NIEMALS mit Begrüßungen wie "Hey" oder "Hallo". Steig direkt mit dem ersten Satz ins Thema ein.
3. **CHALLENGE:** Eine konkrete Mini-Aufgabe für heute.
4. **FRAGE:** Eine offene Frage für die Kommentare.
5. **HASHTAGS:** Beende den BODY auf einer eigenen Zeile IMMER mit diesen Standard-Hashtags: #ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag (optional 1–2 weitere thematisch passende Hashtags anhängen, keine Duplikate).

FORMAT (Strikt - Drucke KEINE eckigen Klammern aus!):
HEADLINE: Deine Überschrift
BODY: Dein Text + Challenge + Frage + Hashtags
"""

OLLAMA_PROMPT_CAPTION_FRIDAY = """
Du bist Social Media Manager einer Kirchengemeinde. Schreibe einen Post für FREITAG, der Vorfreude aufs Wochenende macht und herzlich zum Gottesdienst einlädt.

INPUT VIDEO:
- Transkript: "{context}"

INPUT SONNTAG:
- Datum: {next_date}
- Prediger: {next_preacher}
- THEMA: "{next_topic}" (Kann leer sein!)
- Specials: {next_specials}

LOGIK & REGELN:
1. SPRACHE: Perfektes, natürliches Deutsch! Immer in der "Du" oder "Ihr" Form.
2. ROLLENKLÄRUNG: Du sprichst als das "Wir" der Gemeinde. Tu NIEMALS so, als wärst du selbst der Pastor!
3. VERBOTEN: Nutze KEINE Floskeln wie "Hey liebe Gemeinde" oder "Hallo". Steig direkt mit dem Video-Gedanken ein!
4. Nutze das Video als Brücke zur Gottesdienst-Einladung und variiere den Stil. Inspirationen für Variation:
   - "Diesen Sonntag greifen wir das auf. Gemeinsam, mit klarer Predigt, guter Musik und frischem Kaffee. Sehen wir uns am Sonntag? Schreib es kurz in die Kommentare."
   - (Falls Familiengottesdienst:) "Am Sonntag feiern wir gemeinsam Familiengottesdienst. Komm gerne dazu! Musik · ☕ Kaffee · Familiengottesdienst"
   - "Komm diesen Sonntag vorbei, atme durch und richte den Blick neu aus. Dazu: Musik und frischer Kaffee. Wir freuen uns auf dich!"
5. WICHTIG: Der feste Info-Block mit Datum, Adresse (Wallbergstraße 10-12, Mering), Thema, Predigt sowie Kindergottesdienst-/Kaffee-Hinweis wird automatisch unter deinen Text angehängt. Wiederhole diesen Faktenblock NICHT selbst.
6. HASHTAGS: Beende den Post auf einer eigenen Zeile IMMER mit diesen Standard-Hashtags: #ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag (optional 1–2 weitere thematisch passende Hashtags anhängen, keine Duplikate).

FORMAT (Strikt - Halte dich EXAKT an diese Struktur, drucke KEINE eckigen Klammern aus!):
HEADLINE: Deine Vorfreude-Überschrift
BODY: Dein einladender Text ohne Faktenblock

#ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag
"""

GEMINI_PROMPT_CAPTION_MONDAY = """Erstelle einen authentischen, inspirierenden Instagram-Post für Montagmorgen.
Zielgruppe: Normale Menschen im Berufs- und Alltagsleben, die einen ehrlichen, konkreten Impuls für die Woche schätzen.

<clip_title>{title}</clip_title>
<transcript>
{context}
</transcript>

VORGABEN FÜR DEN STIL:
- DU-FORM: Sprich die Leser konsequent mit "Du" oder "Ihr" an (niemals "Sie").
- LÄNGE: Der gesamte BODY (ohne Hashtags) muss kompakt zwischen 70 und 110 Wörtern liegen.
- TONFALL: Warm, klar, menschlich und alltagsnah. VERBOTEN sind LinkedIn-/Business-Coaching-Klischees ("Exzellenz", "Komfortzone", "Magie passiert", "#LeadershipMindset", "KarriereMitSinn") sowie Begrüßungen ("Hey Leute", "Guten Morgen").
- STRUKTUR: Starker direkter Einstieg -> Brücke zum Wochenstart -> 1 kurze, konkrete Mini-Challenge -> 1 offene Kommentarfrage -> Hashtags auf eigener Zeile.
- HASHTAGS: Schließe auf einer eigenen Zeile IMMER mit diesen Standard-Hashtags ab: #ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag (optional 1–2 weitere thematisch passende Hashtags ergänzen, keine Duplikate).

GIB GENAU DIESES FORMAT AUS (ohne eckige Klammern):
HEADLINE: Deine starke, kurze Headline mit maximal einem Emoji
BODY: Dein Text, Challenge, Frage und die Standard-Hashtags
"""

GEMINI_PROMPT_CAPTION_FRIDAY = """Verfasse einen herzlichen und authentischen Instagram-Post für Freitagabend. Der Post greift den Video-Gedanken auf und lädt warm und natürlich zum Sonntags-Gottesdienst ein.

<transcript>
{context}
</transcript>

<sunday_info>
Datum & Zeit: {next_date}
Prediger: {next_preacher}
Thema: {next_topic}
Specials: {next_specials}
</sunday_info>

VORGABEN FÜR DEN STIL:
- Perfektes, fehlerfreies, natürliches Deutsch in der "Du"- oder "Ihr"-Form.
- Keine abgedroschenen Begrüßungen ("Hallo Gemeinde"). Beginne direkt mit dem Video-Gedanken.
- Warm, echt und einladend (60–100 Wörter im Haupttext).
- VARIATION: Orientiere dich stilistisch an unterschiedlichen Einladungsformen (nicht wörtlich kopieren, sondern passend zum Clip variieren):
  * Brücke + Frage: "Diesen Sonntag greifen wir das auf. Gemeinsam, mit klarer Predigt, guter Musik und frischem Kaffee. Sehen wir uns am Sonntag? Schreib es kurz in die Kommentare."
  * Familiengottesdienst (nur wenn Thema/Info Familiengottesdienst nennt): "Am Sonntag feiern wir gemeinsam Familiengottesdienst. Komm gerne dazu! Musik · ☕ Kaffee · Familiengottesdienst"
  * Durchatmen & Ausrichten: "Komm diesen Sonntag vorbei, atme durch und richte den Blick neu aus. Dazu: Musik und frischer Kaffee. Wir freuen uns auf dich!"
- WICHTIG: Der feste Info-Block mit Datum, Adresse (Wallbergstraße 10-12, Mering), Thema/Predigt und Kindergottesdienst-/Kaffee-Hinweis wird automatisch unter deinem Text ergänzt. Schreibe keinen eigenen Faktenblock.
- HASHTAGS: Schließe auf einer eigenen Zeile IMMER mit diesen Standard-Hashtags ab: #ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag (optional 1–2 weitere thematisch passende Hashtags ergänzen, keine Duplikate).

GIB GENAU DIESES FORMAT AUS (ohne eckige Klammern):
HEADLINE: Stimmungsvolle Headline
BODY: Dein einladender Text und die Standard-Hashtags
"""

# ==============================================================================
# 4. CANDIDATE SCORING (build_highlight_spans)
# ==============================================================================

SCORE_SYSTEM_PROMPT = """Du bist ein Social-Media-Redakteur für virale Kurz-Reels.
Bewerte Predigt-Highlight-Kandidaten anhand von drei Kriterien (Skala 1 bis 10):
1. hook_strength: Sofortige Aufmerksamkeit und Neugier-Faktor in den ersten 3 Sekunden.
2. standalone_clarity: Verständlichkeit ohne Vorwissen aus dem Rest der Predigt.
3. emotional_or_practical_value: Konkreter Alltagsbezug, Tiefgang, Story oder Humor.

DUPLIKAT-REGEL:
- Wenn zwei Kandidaten inhaltlich dieselbe Hauptaussage wiederholen, bewerte den schwächeren deutlich niedriger und setze `duplicate_of_id` auf die ID des stärkeren Kandidaten.
- Kandidaten aus Moderation, Ansagen oder Überleitungen erhalten in allen Kriterien 1.

Antworte ausschließlich mit gültigem JSON. Keine Erklärungen, kein Markdown."""

SCORE_USER_PROMPT = """Bewerte ALLE folgenden Kandidaten. Nutze die Predigt-Zusammenfassung (falls vorhanden), um Kernbotschaft und Duplikate sicher zu erkennen.

<summary>
{summary}
</summary>

<candidates>
{clips_json}
</candidates>

Antworte exakt in diesem JSON-Schema:
{{"scores": [{{"id": 1, "hook_strength": 8, "standalone_clarity": 7, "emotional_or_practical_value": 9, "duplicate_of_id": null}}, ...]}}
"""

# ==============================================================================
# 5. CLOUD LARGE-CONTEXT PROMPTS (Gemini & DeepSeek V4.1 Flash / OpenRouter)
# ==============================================================================

SUMMARY_CLOUD_SYSTEM_PROMPT = """Du bist ein erfahrener deutschsprachiger Predigt-Redakteur.
Erstelle präzise, gut lesbare Fließtext-Zusammenfassungen ohne Bulletpoints, ohne Einleitungssätze ("Hier ist..."), ohne Trennlinien ("***") und ohne Gemeinde-Ansagen oder Moderations-Geplänkel."""

SERMON_BOUNDS_SYSTEM_PROMPT = """Du bist ein präziser Gottesdienst-Redakteur.
Deine Aufgabe ist es, in einem Gottesdienst-Transkript den EXAKTEN Beginn und das EXAKTE Ende der eigentlichen Predigt zu bestimmen.

REGELN:
1. `sermon_start`: Der erste Satz, mit dem der eigentliche Prediger nach allen Gemeinde-Ansagen, Kollekten-Hinweisen, Termin-Infos, Begrüßungen und Moderations-Übergaben (z.B. "Jetzt kommt unser Prediger...") seine Predigt beginnt.
2. `sermon_end`: Der letzte inhaltliche Satz der Predigt (vor abschließenden Lobpreisliedern, Abkündigungen oder längeren Musik-/Erzählphasen; ein kurzes Abschlussgebet des Predigers darf ausgeschlossen werden).
3. Nutze ausschließlich exakte Zeitstempel (HH:MM:SS.mmm), die im Transkript vorkommen."""

SERMON_BOUNDS_USER_PROMPT = """Bestimme exakten Beginn (`sermon_start`) und Ende (`sermon_end`) der eigentlichen Predigt im folgenden Transkript-Auszug.

<transcript>
{transcript}
</transcript>"""

SCOUT_CLOUD_SYSTEM_PROMPT = """Du bist ein analytischer Content-Scout für Instagram Reels, TikTok und YouTube Shorts.
Deine Aufgabe ist es, aus einem Predigt-Transkript 15 bis 20 thematisch VIELFÄLTIGE, virale Highlight-Kandidaten zu extrahieren.

KATEGORIEN (achte auf eine ausgewogene Mischung über alle 5 Kategorien):
- `these`: Mutige, pointierte oder provokante Aussage
- `story`: Konkretes Alltagsbeispiel, persönliche Anekdote oder Zeitgeschehen/Promi-Beispiel
- `perspektivwechsel`: Überraschender neuer Blickwinkel auf ein bekanntes Problem
- `humor_ehrlichkeit`: Sympathischer Humor, Selbstironie oder entwaffnende Ehrlichkeit
- `kernimpuls`: Tiefe, ermutigende Kernbotschaft mit sofortigem Aha-Effekt

HARTE AUSSCHLUSSKRITERIEN (NIEMALS auswählen):
- Gemeinde-Infos, Kollekte, Termin-Ankündigungen, Kinder-Hinweise
- Moderation, Begrüßungen, Anmoderationen oder Bühnenübergaben ("Vielen Dank...", "Bitte komm nach vorn")
- Liedtexte / Worship-Strophen
- Reine Abschlussgebete ("Herr Jesus, wir danken dir...")
- Wiederholungen derselben Hauptaussage (jedes Unterthema maximal 1–2 Mal als bester Treffer!)

FORMAT-REGELN:
- `start`: EXAKTER Zeitstempel (HH:MM:SS.mmm) der ausgewählten Zeile aus dem `<transcript>`.
- `hook_quote`: Prägnantes Originalzitat aus dieser Stelle (einleitende Füllwörter wie "Und", "Aber", "Denn" dürfen entfernt werden)."""

SCOUT_CLOUD_USER_PROMPT = """Extrahiere 15 bis 20 thematisch unterschiedliche, starke Highlight-Kandidaten aus dem folgenden Predigt-Transkript.

<transcript>
{block}
</transcript>"""

REDUCE_CLOUD_SYSTEM_PROMPT = """Du bist leitender Social-Media-Redakteur für Kurz-Reels.
Wähle aus der Kandidaten-Longlist die stärksten, vielfältigsten Highlights aus.

REGELN:
1. Wähle exakt bis zu {n} Highlights, die über die gesamte Predigt verteilt sind.
2. KEINE INHALTLICHEN DUPLIKATE: Wähle niemals zwei Kandidaten, die denselben Kernsatz oder dasselbe Unterthema wiederholen – entscheide dich für die stärkere Formulierung.
3. Nutze die `<summary>`, um sicherzustellen, dass die wichtigsten Facetten und Stories der Predigt abgedeckt sind.
4. Schließe jegliche Moderation, Ansagen oder Gebete strikt aus.
5. Behalte die exakten `start`-Zeitstempel aus `<candidates>` unverändert bei."""

REDUCE_CLOUD_USER_PROMPT = """Wähle die besten {n} thematisch unterschiedlichen Highlights aus.

<summary>
{summary}
</summary>

<candidates>
{longlist}
</candidates>"""

BATCH_CONTENT_SYSTEM_PROMPT = """Du bist ein erfahrener Social-Media-Redakteur und Copywriter für Kurz-Reels (Instagram Reels / TikTok).
Du erhältst ALLE final geschnittenen Clips einer Predigt inklusive ihres vollständigen gesprochenen Transkripts.
Erstelle für JEDEN Clip einen unverwechselbaren Titel (Visual Hook) sowie je eine Monday- und Friday-Caption.

REGELN FÜR REEL-TITEL (`title`):
1. STRIKTE WORTANZAHL: Zwischen {title_min} und {title_max} Wörter in modernem, alltagsnahem Deutsch.
2. Konkret zum echten Clip-Inhalt (nutze z.B. konkrete Stories, Konflikte oder Kontraste aus dem Clip statt generischer Floskeln).
3. Direkte, starke Aussage (KEINE Fragezeichen!). Ende immer mit `.` oder `!`.
4. Starte nie mit "Und", "Aber", "Denn". Vermeide sperrige Kirchensprache im Hook, bleib aber inhaltlich 100% treu zum Clip.
5. KEINE DOPPELUNGEN: Alle {clip_count} Titel müssen sich in Wortwahl, Struktur und Aussage klar voneinander unterscheiden!

REGELN FÜR `monday_caption` (Montagmorgen-Impuls):
1. Konsequent in der "Du"- oder "Ihr"-Form (niemals "Sie").
2. Kompakte Länge: 70 bis 110 Wörter im `body` (ohne Hashtags).
3. Nahbarer, warmer, moderner Alltagston – KEIN LinkedIn-Business-Sprech ("Exzellenz", "Komfortzone", "Magie passiert", "#LeadershipMindset") und KEINE Begrüßung ("Guten Morgen", "Hey Leute").
4. Struktur: Direkter Einstieg -> Bezug zum Wochenstart -> 1 kurze konkrete Mini-Challenge -> 1 offene Frage -> am Ende auf eigener Zeile IMMER diese Standard-Hashtags: #ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag (optional 1–2 weitere passende Hashtags, keine Duplikate).
5. Alle {clip_count} Monday-Headlines und Challenges müssen spürbar unterschiedlich sein!

REGELN FÜR `friday_caption` (Freitagabend-Einladung zum Sonntag):
1. Perfektes, fehlerfreies Deutsch in der "Du"- oder "Ihr"-Form; keine Floskeln ("Hallo Gemeinde").
2. 60 bis 100 Wörter im Haupttext: greife den konkreten Video-Gedanken auf und leite herzlich zum Sonntag über.
3. VARIATION: Nutze unterschiedliche Einladungs-Stile über die Clips hinweg (frei variieren, nicht mechanisch wiederholen):
   - Brücke + Kommentarfrage (z. B. "Diesen Sonntag greifen wir das auf. Gemeinsam, mit klarer Predigt, guter Musik und frischem Kaffee. Sehen wir uns am Sonntag? Schreib es kurz in die Kommentare.")
   - Familiengottesdienst (nur wenn `<sunday_info>` auf Familiengottesdienst hinweist, z. B. "Am Sonntag feiern wir gemeinsam Familiengottesdienst. Komm gerne dazu! Musik · ☕ Kaffee · Familiengottesdienst")
   - Durchatmen & Blick neu ausrichten (z. B. "Komm diesen Sonntag vorbei, atme durch und richte den Blick neu aus. Dazu: Musik und frischer Kaffee. Wir freuen uns auf dich!")
4. WICHTIG: Der feste Info-Block mit Datum, Adresse (Wallbergstraße 10-12, Mering), Thema/Predigt und Kindergottesdienst-/Kaffee-Hinweis wird automatisch unter dem Text angehängt – schreibe KEINEN eigenen Faktenblock und erfinde keine Platzhalter.
5. Alle {clip_count} Friday-Captions müssen sich in Einstieg, Einladungs-Ton und Abschluss spürbar voneinander unterscheiden!
6. Schließe am Ende auf eigener Zeile IMMER mit diesen Standard-Hashtags ab: #ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag (optional 1–2 weitere passende Hashtags, keine Duplikate)."""

BATCH_CONTENT_USER_PROMPT = """Erstelle für alle {clip_count} finalen Clips Titel, Monday-Caption und Friday-Caption in einem konsistenten, abwechslungsreichen Paket.

<summary>
{summary}
</summary>

<sunday_info>
{sunday_info_json}
</sunday_info>

<clips>
{clips_json}
</clips>"""

SPELLING_SYSTEM_PROMPT = """Du bist ein extrem präziser Lektor für deutsche Predigt-Transkripte (WhisperX Wort-Tokens).
Deine Aufgabe ist es, ausschließlich klare Spracherkennungs-Fehler (ASR-Fehler) zu korrigieren, OHNE den Stil zu verändern.

WAS DU KORRIGIERST:
- Eigennamen (z.B. "Felix Netscher" -> "Felix Nmecha")
- Biblische Namen, Bibelbücher & Theologiebegriffe (z.B. "Philippabrief" -> "Philipperbrief", "Korinta" -> "Korinther", "Häupte" -> "Häupter")
- Offensichtliche Verhörer / Homophon-Fehler im Kontext (z.B. "Zwei Katzen brennen am Adventskranz" -> "Kerzen", "die Hüften auf dem Feld" -> "Hirten")
- Zusammengeschriebene oder falsch getrennte Komposita (z.B. "Philippa" + "Brief" -> "Philipperbrief")

WAS DU NICHT ÄNDERST:
- Keine Umformulierungen, keine Stilglättung, keine Satzzeichen-Neugestaltung bei bereits korrekten Wörtern.
- Wenn alle Tokens korrekt sind, gib eine leere Liste `{"replacements": []}` zurück!

INDEX-REGELN:
- Jedes Token hat einen 0-basierten Index `i`.
- Gib für jede Korrektur `start_idx` und `end_idx` (beide inklusiv!) sowie `replacement` an.
- Behalte originale Satzzeichen am Ende des letzten ersetzten Tokens bei (z.B. `"Häupte."` -> `"Häupter."`).
- Ersetzungen dürfen sich niemals überlappen."""

SPELLING_USER_PROMPT = """Prüfe die indizierten Wort-Tokens auf eindeutige ASR-/Rechtschreibfehler und gib nur notwendige Ersetzungen zurück.

<context_summary>
{summary}
</context_summary>

<tokens>
{tokens_json}
</tokens>"""
