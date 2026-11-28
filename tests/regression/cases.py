"""Inputs for the regression cases, one per defect reproduced in the review.

`finding` is the row number in the "Review findings" table of the overhaul
plan. The legacy tests show each defect in legacy/telecom_transcript_analyzer.py;
the rebuild tests state the correct behaviour the Build phase must deliver.
"""

# Finding 5: cleaning deletes content words, clock times and line openers.
CLEAN_CONTENT_WORD = "I like the plan"
CLEAN_CLOCK_TIMES = "Call me at 5:00 about the 3:45 appointment"
CLEAN_LINE_OPENER = "Note: the router is new"

# Finding 4: sentence splitting ignores the ideographic full stop.
JAPANESE_FOUR_SENTENCES = (
    "インターネットが繋がりません。昨日から使えません。料金を返してください。とても困っています。"
)

# Finding 6: speaker detection is ASCII-only and treats any "word:" as a speaker.
TXT_NON_ASCII_SPEAKERS = "Agent: Hello\nJosé: Hola, buenos días\n田中: こんにちは\n"
TXT_FALSE_SPEAKERS = "Agent: Hello\nNote: the time was 10:30\nhttp://example.com: test\n"

# Finding 7: subtitle and CSV parsing.
VTT_HOUR_TIMESTAMPS_AND_VOICE_TAG = (
    "WEBVTT\n\n"
    "00:00:01.000 --> 00:00:04.000\n<v Agent>Hello there</v>\n\n"
    "00:00:05.000 --> 00:00:08.000\nSecond cue\n"
)
SRT_CRLF = (
    b"1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\n\r\n"
    b"2\r\n00:00:03,000 --> 00:00:04,000\r\nWorld\r\n"
)
CSV_WITH_SHORT_ROW = "speaker,text\nAgent,Hello\nCustomer\nAgent,Goodbye\n"

# Finding 13: keywords keep stopwords outside English; generic words count
# as telecom terms.
SPANISH_COMPLAINT = (
    "Hola, llamo porque el servicio de internet no funciona desde ayer. "
    "La factura es muy alta y el servicio es muy malo. "
    "Quiero cancelar el contrato porque la empresa no responde."
)
SPANISH_STOPWORDS = {"el", "la", "de", "es", "no", "porque", "muy", "y"}
NON_TELECOM_SENTENCE = (
    "In any case, the issue with my bank account is that the plan to visit was a problem."
)

# Finding 3: sentiment is English-only.
GERMAN_NEGATIVE = "Der Service ist furchtbar und ich bin sehr wütend."
JAPANESE_NEGATIVE = "サービスは最悪で、とても怒っています。"
