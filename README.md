# What is associated with a game's popularity on Steam?

## Dataset
https://www.kaggle.com/datasets/fronkongames/steam-games-dataset
Download `games.csv` into `data/` (not committed because of its size).

## Objective
Find which factors are associated with a game's estimated owners, and test how well
popularity can be predicted from information available at release.

## Run
    pip install -r requirements.txt
    # create a file named .env containing: GOOGLE_API_KEY=your_key
    streamlit run src/app.py

## Structure
`src/` code, `figures/` generated figures, `report/` AI log, notes and PDF, `data/` dataset.
