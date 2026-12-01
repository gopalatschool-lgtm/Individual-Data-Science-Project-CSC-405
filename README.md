# What Is Associated with a Game's Popularity on Steam?

CSC 405 Data Science, Fall 2026 · Individual Project · Gopal Vulli

An interactive Streamlit report that walks through a complete data science workflow on the Steam
games dataset, with a Groq-powered AI assistant (LangChain) whose advice is critically evaluated at
each major decision.

## Dataset

- **Source:** Steam Games Dataset (Fronkon Games), Kaggle
  https://www.kaggle.com/datasets/fronkongames/steam-games-dataset
- **File used:** `games.csv` (125,855 rows, 40 columns). It is not committed because of its size.
- **Known quirk:** the raw header lists 39 names for 40 fields (a comma is missing between
  `Discount` and `DLC count`). The code repairs this automatically.

## Objective

**Research question:** What factors are associated with a video game's success on Steam, and can
we predict its popularity using information available at release?

- **Target:** log10 of the midpoint of the *Estimated owners* range (a binned third-party estimate).
- **Goals:** (1) see how estimated ownership varies by genre, price and release year;
  (2) run formal association tests (Kruskal-Wallis, Spearman); (3) check how well release-related
  features predict ownership with a baseline and advanced models.
- **Headline results:** 101,273 games after cleaning. Review counts and playtime correlate strongly
  with ownership (rho about 0.57 to 0.58) but only exist after release. Genre (epsilon² = 0.018)
  and price (rho = -0.04) are weak. Random Forest was the best model (test R² = 0.382), so release
  information explains only part of popularity.

## How to run

**1. Get the code and install dependencies** (Python 3.10 or newer; developed with 3.14)

    git clone https://github.com/gopalatschool-lgtm/Individual-Data-Science-Project-CSC-405.git
    cd Individual-Data-Science-Project-CSC-405
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

**2. Add the dataset**

Download `games.csv` from the Kaggle link above and place it at `data/games.csv`.

**3. Add your Groq API key**

Create a file named `.env` in the project root (it is git-ignored, so the key is never committed):

    GROQ_API_KEY=your_key_here

Optional: set `GROQ_MODEL` in `.env` to use a different model. The default is `openai/gpt-oss-120b`.

**4. Launch the Streamlit report**

    streamlit run src/app.py

The first run trains the models and builds every figure, which takes a few minutes. After that the
result is cached. Use the sidebar to move between sections. In sections with an AI panel, click
**Ask Groq**, then fill in the five evaluation questions and **Save to AI log**.

**5. Export the PDF report**

    python src/build_report.py

This writes `report/final_report.pdf` from the saved results and the AI log, and prints a warning
for any AI topic that is missing or incomplete.

## Project structure

    data/                  dataset (games.csv, not committed)
    src/
      app.py               Streamlit app and Groq assistant (LangChain)
      analysis.py          loading, cleaning, tests and models
      content.py           report text, tables and figures (shared by app and PDF)
      build_report.py      builds the PDF report
    figures/               generated figures
    report/
      ai_log.json          every AI prompt, response and evaluation
      notes.json           report notes
      final_report.pdf     exported PDF report
    requirements.txt       Python dependencies
    README.md

## Workflow covered in the report

1. Dataset overview
2. Cleaning, missing values (with justification) and outliers (1.5 x IQR rule)
3. Exploratory analysis: descriptive statistics, group-by tables and figures
4. Statistical analysis: Kruskal-Wallis (genre) and Spearman correlations, with hypotheses, test
   statistics, p-values, effect sizes and interpretation
5. Machine learning: mean predictor, linear regression baseline, Random Forest and Gradient
   Boosting, with a leakage check and limitations
6. Conclusions, limitations and future work
7. AI-assisted analysis: for each major decision, the prompt, Groq's response, and whether it was
   accepted, modified or rejected, with evidence and reasoning

## AI use

The AI assistant runs inside the Streamlit app through LangChain and the Groq API. Each topic's
prompt, response and critical evaluation is saved in `report/ai_log.json` and summarized in
Section 7 of the PDF. Claude (Anthropic) was also used outside the app to help plan the project and
draft code and report text.

## References

Full references are in the PDF report (Kruskal-Wallis, Spearman, Cohen, Breiman, Friedman,
scikit-learn, SciPy).
