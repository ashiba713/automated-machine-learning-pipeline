# ML Classifier Pro

A stunning, interactive web application that showcases a complete, production-ready Machine Learning Classification pipeline. Built with React, Vite, Tailwind CSS, Framer Motion, and Recharts.

![ML Classifier Pro](https://img.shields.io/badge/React-19.2.6-61DAFB?logo=react)
![Vite](https://img.shields.io/badge/Vite-7.3.2-646CFF?logo=vite)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4.1.17-06B6D4?logo=tailwindcss)
![TypeScript](https://img.shields.io/badge/TypeScript-5.9.3-3178C6?logo=typescript)

## Live Demo

The application presents a complete ML Classification project with:
- **6 Python modules** with full source code and syntax highlighting
- **5 ML algorithms** compared with interactive charts
- **Interactive visualizations** including bar charts, radar charts, and confusion matrices
- **Terminal output simulation** showing real execution results
- **Installation guide** with copy-to-clipboard commands

## Features

### Web Application
- **Dark-themed UI** with glassmorphism effects and gradient accents
- **Scroll-triggered animations** powered by Framer Motion
- **Interactive code explorer** with Python syntax highlighting
- **Model comparison dashboard** with Recharts visualizations
- **Responsive design** optimized for all screen sizes
- **Copy-to-clipboard** functionality for all code blocks
- **Interactive folder tree** showing project structure

### ML Pipeline (Showcased)
The application presents a complete Python ML project that:
- Loads any labeled CSV dataset automatically
- Handles missing values with smart imputation
- Encodes categorical variables (One-Hot + Label encoding)
- Engineers ratio features for correlated pairs
- Splits data with stratification
- Scales features with StandardScaler
- Trains 5 algorithms: Logistic Regression, Decision Tree, Random Forest, KNN, SVM
- Compares models on Accuracy, Precision, Recall, F1 Score
- Auto-selects the best model
- Generates confusion matrices, ROC curves, and feature importance plots

## Tech Stack

| Technology | Purpose |
|-----------|---------|
| React 19 | UI framework |
| Vite 7 | Build tool & dev server |
| Tailwind CSS 4 | Utility-first styling |
| TypeScript | Type safety |
| Framer Motion | Animations & transitions |
| Recharts | Data visualizations |
| Lucide React | Icon library |

## Project Structure

```
ml-classifier-pro/
├── index.html              # HTML entry point
├── package.json            # Dependencies & scripts
├── vite.config.ts          # Vite configuration
├── tsconfig.json           # TypeScript configuration
├── tailwind.config.ts      # Tailwind CSS configuration
├── README.md               # This file
├── src/
│   ├── main.tsx            # React entry point
│   ├── App.tsx             # Main application component
│   ├── index.css           # Global styles & Tailwind imports
│   ├── utils/
│   │   └── cn.ts           # Tailwind class merge utility
│   └── data/
│       └── projectData.ts  # All Python code & project data
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ml-classifier-pro.git
cd ml-classifier-pro

# Install dependencies
npm install

# Start development server
npm run dev

# Build for production
npm run build
```

## Python Project Files

The application showcases these production-quality Python modules:

### `main.py`
CLI entry point with argument parsing, pipeline orchestration, and comprehensive error handling.

### `preprocessing.py`
`DataPreprocessor` class handling:
- CSV loading with validation
- Missing value imputation (median for numeric, mode for categorical)
- Target encoding with LabelEncoder
- Feature engineering (ratio features for correlated pairs)
- Stratified train/test splitting
- StandardScaler normalization
- One-Hot encoding for categorical features

### `model.py`
`ModelTrainer` class implementing:
- 5 classification algorithms with optimized defaults
- Weighted metrics for multi-class problems
- Automatic best model selection by F1 score
- Classification report generation
- Results comparison DataFrame

### `visualization.py`
`Visualizer` class generating:
- Model comparison bar charts
- Confusion matrix grids
- Feature importance plots (tree-based models)
- ROC curves with micro-averaging

### `utils.py`
Utility functions:
- Configurable logger setup
- Execution timer decorator
- DataFrame validation
- Results CSV export

### `requirements.txt`
```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
```

## Usage

### Web Application
```bash
npm run dev
# Open http://localhost:5173
```

### Python Pipeline
```bash
# Basic usage
python main.py --data data/iris.csv --target species

# Custom test split
python main.py --data data/churn.csv --target churn --test-size 0.25

# Custom output directory
python main.py --data data/sales.csv --target category --output results/
```

## Screenshots

### Hero Section
Full-screen animated landing with project statistics and gradient effects.

### Pipeline Overview
6-step visual breakdown showing how data flows from raw CSV to trained model.

### Code Explorer
Tabbed interface with Python syntax highlighting for all 6 project files.

### Model Comparison
Interactive bar charts and radar charts comparing 5 ML algorithms.

### Confusion Matrices
Color-coded confusion matrices for top-performing models.

### Installation Guide
Step-by-step setup with copy-to-clipboard terminal commands.

## Key Design Decisions

1. **Single-file data module** — All Python code lives in `projectData.ts` for easy maintenance and zero external asset dependencies
2. **Custom syntax highlighter** — Lightweight regex-based Python highlighting without heavy Prism.js dependency
3. **Framer Motion `useInView`** — Scroll-triggered animations that only play once for performance
4. **Recharts responsive containers** — Charts adapt to container width automatically
5. **Glassmorphism cards** — `backdrop-filter` with semi-transparent backgrounds for depth

## Future Enhancements

- [ ] Add a live Python code execution sandbox (Pyodide/WASM)
- [ ] Integrate with actual CSV upload and server-side processing
- [ ] Add model download functionality (pickled model export)
- [ ] Implement hyperparameter tuning visualization
- [ ] Add SHAP value explanation charts
- [ ] Support for regression tasks showcase
- [ ] Dark/light theme toggle
- [ ] Export project as downloadable ZIP

## License

MIT License — feel free to use this project for educational and commercial purposes.

## Author

Built by a Senior Machine Learning Engineer with 15+ years of experience.

---

**Note:** This web application is a showcase/presentation layer. The actual Python ML pipeline code is production-ready and can be extracted and used independently in any Python environment with the dependencies listed in `requirements.txt`.
