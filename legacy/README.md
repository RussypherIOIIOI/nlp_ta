Legacy application
This folder holds the original single-file desktop application, kept until the rebuild in the repository root reaches parity on English. Run every command below from this legacy/ folder.

nlp_ta_v2.3
NLP-powered transcript analysis tool for telecom professionals, built with PySide6 (Qt for Python) featuring a Matrix-themed GUI

NLP-TA (Natural Language Processing-Transcript Analyzing)
A comprehensive NLP-powered transcript analysis tool for telecom professionals, built with PySide6 (Qt for Python) featuring a Matrix-themed GUI.

Python PySide6 NLP License

Overview
NLP-TA (Natural Language Processing-Transcript Analyzing) is a single-file Python desktop application designed for analyzing text transcripts with a focus on telecommunications-specific insights. It combines robust NLP backend processing with a professional, Matrix-themed graphical user interface to transform unstructured conversational data into actionable intelligence.

The application supports multiple transcript formats (.txt, .vtt, .srt, .csv) and provides comprehensive analysis including sentiment analysis, keyword extraction, named entity recognition, speaker diarization, text summarization, topic modeling, and telecom-specific keyword detection — all visualized through interactive charts and word clouds.

Features
Frontend (PySide6 GUI)
Matrix-themed Interface: Retro black and green color scheme inspired by The Matrix
Multi-tab Analysis Dashboard: Overview, Sentiment, Keywords, Entities, Speakers, Summary, Topics, Telecom, Visualizations
Transcript Editor: Full-featured text editor with undo/redo, search, zoom, and syntax awareness
Segment Viewer: Table view of parsed transcript segments with speaker and timestamp columns
Interactive Visualizations: Embedded matplotlib charts with Matrix-styled rendering
File Operations: Open, Save, Save As, Print, Export (JSON/CSV/Text)
Keyboard Shortcuts: Full set of professional shortcuts (Ctrl+O, Ctrl+S, Ctrl+R, etc.)
Backend (NLP Analysis Engine)
Transcript Ingestion: Reads .txt, .vtt (WebVTT), .srt (SubRip), and .csv files with automatic encoding detection
Text Preprocessing: Timestamp removal, speaker ID cleaning, filler word removal, normalization, tokenization
Sentiment Analysis: Dual-engine analysis using VADER (NLTK) and TextBlob with per-sentence breakdown
Keyword Extraction: Word frequency, TF-IDF scoring, bigrams, trigrams, and vocabulary richness metrics
Named Entity Recognition (NER): spaCy-powered extraction of persons, organizations, locations, and more
Speaker Diarization: Identifies speakers, calculates talk share, word counts, and per-speaker sentiment
Text Summarization: LSA and LexRank algorithms via sumy with configurable sentence count
Topic Modeling: Latent Dirichlet Allocation (LDA) via scikit-learn with adjustable topic count
Telecom Analysis: Domain-specific keyword detection across 5 categories (Network, Service, Customer, Technical, Compliance)
Word Cloud Generation: Matrix-styled word clouds with green color palette
Sentiment Trend Visualization: Scatter plots with moving average overlay
Security
No runtime software installs: the spaCy model is pinned by version and sha256 in requirements.txt and installed with the other dependencies, never downloaded by the application
NLTK data is downloaded by setup.sh or the command below; if it is missing when the application runs, NLTK fetches the stopwords and punkt_tab packages on first use, with TLS verification on
TLS certificate verification is never disabled
File extension and size checks (100MB max) before a file is read
Encoding detection with chardet
Null byte removal from input text
Quick Start
Prerequisites
Python 3.12 to 3.15 (clean installs tested on 3.12.3, 3.13.18 and 3.15.2). On 3.15, wordcloud has no prebuilt wheel yet, so pip compiles it and a C compiler is needed (on Windows, the Microsoft C++ Build Tools)
pip (Python package manager)
Installation
Clone the repository and change into this folder:

git clone https://github.com/RussypherIOIIOI/nlp_ta.git
cd nlp_ta/legacy
Create a virtual environment (recommended):

python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
Install dependencies (this also installs the spaCy model en_core_web_sm, pinned by checksum):

pip install -r requirements.txt
Download NLTK data:

python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('vader_lexicon'); nltk.download('wordnet'); nltk.download('omw-1.4')"
Run the application:

python telecom_transcript_analyzer.py
Or use the automated setup script:

chmod +x setup.sh
./setup.sh
Run the tests:

pip install -r requirements-dev.txt
python -m pytest -q tests
Usage Guide
Loading a Transcript
Click "Load Transcript" in the header bar or use Ctrl+O
Select a supported file (.txt, .vtt, .srt, .csv)
The transcript appears in the left panel with raw text and parsed segments
Running Analysis
Click "Analyze" or press Ctrl+R
Watch the progress bar as the NLP engine processes the transcript
Results populate across all analysis tabs automatically
Analysis Tabs
Tab	Description
Overview	Dashboard with key metrics, sentiment summary, and quick stats
Sentiment	VADER/TextBlob scores, sentiment distribution chart, per-sentence trend
Keywords	Word frequency, TF-IDF, bigrams, trigrams, and word cloud
Entities	Named entities (people, orgs, locations) with type breakdown chart
Speakers	Speaker diarization with talk share pie chart and sentiment comparison
Summary	LSA and LexRank extractive summaries with adjustable length
Topics	LDA topic modeling with configurable topic count
Telecom	Telecom-specific keyword analysis across 5 industry categories
Visualizations	Additional keyword frequency bar chart
Exporting Results
JSON: Full structured analysis data
CSV: Tabular format for spreadsheet analysis
Text Report: Human-readable formatted report
Print: Print preview with full transcript and analysis
Editing & Search
Edit transcript text directly in the Raw Transcript tab
Use Ctrl+F or the search bar to find text
Ctrl+Z/Y for undo/redo
Ctrl++/-/0 for zoom in/out/reset
Supported File Formats
Format	Extension	Description
Plain Text	.txt	Speaker labels detected via Speaker: text pattern
WebVTT	.vtt	Web Video Text Tracks with timestamps
SubRip	.srt	SubRip subtitle format with timestamps
CSV	.csv	Comma-separated with auto-detected columns (speaker, text, timestamp)
Project Structure
nlp-ta/
├── telecom_transcript_analyzer.py   # Main application (single file)
├── requirements.txt                 # Python dependencies, including the pinned spaCy model
├── requirements-dev.txt             # Test dependencies
├── setup.sh                         # Automated setup script
├── tests/
│   └── test_safety.py               # Checks that no runtime install or TLS bypass exists
└── README.md                        # This file
Telecom Keyword Categories
The analyzer detects keywords across five telecom-specific categories:

Network: bandwidth, latency, throughput, 5G, LTE, WiFi, router, firewall, VPN, DNS, etc.
Service: plan, subscription, billing, upgrade, cancellation, roaming, data cap, etc.
Customer: complaint, resolution, escalation, ticket, satisfaction, FCR, hold time, etc.
Technical: troubleshoot, firmware, configuration, provisioning, signal, coverage, antenna, etc.
Compliance: regulation, FCC, GDPR, privacy, encryption, SLA, KPI, audit, etc.
Keyboard Shortcuts
Shortcut	Action
Ctrl+O	Open transcript file
Ctrl+S	Save transcript
Ctrl+Shift+S	Save As
Ctrl+R	Run full analysis
Ctrl+P	Print
Ctrl+F	Find in transcript
Ctrl+Z	Undo
Ctrl+Y	Redo
Ctrl++	Zoom in
Ctrl+-	Zoom out
Ctrl+0	Reset zoom
Ctrl+Q	Exit
Dependencies
Library	Purpose
PySide6	Qt GUI framework (LGPL license)
spaCy + en_core_web_sm	Named Entity Recognition, tokenization
NLTK	Sentiment analysis (VADER), stopwords, tokenization
TextBlob	Sentiment polarity and subjectivity
scikit-learn	Topic modeling (LDA), TF-IDF vectorization
numpy	Numeric arrays for scoring and charts
pandas	Data handling and CSV export
matplotlib	Chart and visualization rendering
wordcloud	Word cloud generation
sumy	Text summarization (LSA, LexRank)
chardet	Automatic file encoding detection
Packaging as Executable
To create a standalone executable:

pip install pyinstaller
pyinstaller --onefile --windowed --name "NLP-TA" telecom_transcript_analyzer.py
The executable will be in the dist/ directory.

This build is not tested. PyInstaller does not bundle the spaCy model by default, so the executable may fall back to the regex entity recognizer. The desktop window is being retired in the rebuild, which ships as a Docker image instead.

Author
Russ

License
MIT License — See LICENSE file for details.
