# Sai Rohith AI/ML Portfolio

This package is ready for a static host such as GitHub Pages.

## Main files

- `index.html` — professional landing page with three portfolio artifacts
- `timeline.html` — interactive AI history artifact with a concise reflection
- `teamflow.html` — responsible generative-AI case study with evidence and reflection
- `deep-learning.html` — Fashion-MNIST ANN/CNN analysis, leadership application, ethics, and reflection
- `styles.css` and `script.js` — shared responsive portfolio design
- `resume.pdf` — resume linked throughout the site

## Python evidence

The deep-learning artifact includes:

- `code/fashion_mnist_analysis.py`
- `code/model_results.json`
- `data/fashion_train.csv`
- `data/fashion_test.csv`
- generated evidence images in `assets/`

Run the analysis from the project root:

```bash
python -m pip install -r requirements.txt
python code/fashion_mnist_analysis.py
```

The CSV files are a compact reproducible sample derived from Fashion-MNIST. The portfolio page links to the Kaggle listing and the official Zalando repository. For a larger experiment, replace the compact files with the full Kaggle Fashion-MNIST CSV files while keeping the same filenames and label-last-column structure.