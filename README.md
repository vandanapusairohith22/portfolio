# Sai Rohith AI/ML Portfolio

This package is ready for a static host such as GitHub Pages.

## Main files

- `index.html` — professional bio, personal value proposition, target audience, and six artifacts
- `timeline.html` — Artifact 1: interactive AI history and research synthesis
- `teamflow.html` — Artifact 2: responsible generative-AI case study with test evidence
- `deep-learning.html` — Artifact 3: Fashion-MNIST ANN/CNN analysis with code and outputs
- `linnerud-wellness.html` — Artifact 4: uncommon wellness dataset, Ridge regression, validation, and outputs
- `change-leadership.html` — Artifact 5: Workshop 6 personal framework for inclusive AI change leadership
- `steel-energy-intelligence.html` — Artifact 6: final integrated analysis of a real industrial energy dataset
- `styles.css` and `script.js` — shared responsive portfolio design
- `resume.pdf` — resume linked throughout the site

## Python evidence

The machine-learning artifacts include:

- `code/fashion_mnist_analysis.py`
- `code/model_results.json`
- `data/fashion_train.csv`
- `data/fashion_test.csv`
- generated evidence images in `assets/`
- `code/linnerud_wellness_analysis.py`
- `code/linnerud_results.json`
- `data/linnerud_wellness.csv`
- `assets/linnerud-correlation.png`
- `assets/linnerud-predictions.png`
- `code/steel_energy_analysis.py`
- `code/steel_energy_results.json`
- `data/steel_industry_energy.csv`
- `assets/steel_usage_patterns.png`
- `assets/steel_forecast_results.png`
- `assets/steel_load_confusion.png`

Run the analysis from the project root:

```bash
python -m pip install -r requirements.txt
python code/fashion_mnist_analysis.py
python code/linnerud_wellness_analysis.py
python code/steel_energy_analysis.py
```

The CSV files are a compact reproducible sample derived from Fashion-MNIST. The portfolio page links to the Kaggle listing and the official Zalando repository. For a larger experiment, replace the compact files with the full Kaggle Fashion-MNIST CSV files while keeping the same filenames and label-last-column structure.
