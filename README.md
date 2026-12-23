# Handwritten number tables to CSV

[![CI](https://github.com/egatzinski/handwritten-digit-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/egatzinski/handwritten-digit-recognition/actions/workflows/ci.yml)

Photograph a page of handwritten numbers, get a CSV file with the same rows and columns and a confidence for every value.

Based on my MSc Data Science dissertation, University of Manchester (2023); rebuilt and extended.

![Numbers found and read on a generated sheet](docs/figures/example.jpg)

*A generated test sheet. The red text is what the program read: 48 of the 50 numbers are right; 27 was read as 22 and 927.25 as 92.25.*

## Results

100 unseen generated sheets with 3,185 handwritten numbers. "Read exactly" means every digit and the decimal point are right; a number that was not found counts as wrong.

| Method | Numbers found | Read exactly (95% CI) | Character error rate | Right value in the right cell |
|---|---|---|---|---|
| **YOLO finds, YOLO reads** | 99.97% | 97.4% (96.8% to 97.9%) | 0.8% | 94.6% |
| YOLO finds, MNIST CNN reads | 99.97% | 78.4% (76.6% to 80.0%) | 9.1% | 76.1% |
| YOLO finds, Tesseract reads | 99.97% | 19.2% (17.7% to 20.8%) | 48.3% | 18.6% |
| Tesseract alone | 62.9% | 13.8% (12.4% to 15.4%) | 57.4% | 8.9% |

When every reader gets the numbers cut out at their true positions, so that only reading is tested:

| Reader | Read exactly (95% CI) | Character error rate |
|---|---|---|
| YOLO | 97.1% (96.6% to 97.6%) | 0.9% |
| MNIST CNN | 79.3% (77.6% to 80.9%) | 8.8% |
| Tesseract | 19.3% (17.8% to 20.9%) | 48.4% |

- **Finding the numbers is close to solved on these sheets**, so the remaining errors are misread characters and layout: about 3% of numbers were read correctly but put in the wrong row or column.
- **The CNN is a good classifier but a weak reader.** It gets 99.3% of single MNIST test digits right, but it needs every number cut into clean single digits first, and touching digits break that step. YOLO finds and classifies the digits in one go.
- **Tesseract is built for printed text**, so it is a reference point here, not a competitor. Its settings were the best of 20 tried on validation sheets.

**These scores do not show accuracy on real notebooks.** The sheets are generated, and the training sheets come from the same generator. The dissertation reported an accuracy that "exceeded 95%"; that is the dissertation's own figure, on images that are not published, and it was not reproduced here.

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[YOLOv8n detector<br/>finds whole numbers]
    B --> C{Reader}
    C -->|default| D[YOLOv8n<br/>digits and points]
    C -->|baseline| E[Segmentation<br/>+ MNIST CNN]
    C -->|baseline| F[Tesseract]
    D --> G[Rows and columns]
    E --> G
    F --> G
    G --> H[CSV with confidences]
```

- **Data.** Real MNIST digits are written into random tables, then tilted, blurred, unevenly lit and made noisy. Training sheets use only MNIST training digits and test sheets only MNIST test digits, so the models never saw a test digit during training. The YOLO models start from weights pretrained on COCO photos. Settings were chosen on separate validation sheets.
- **Rows and columns.** Each number is linked to its nearest neighbour on the right, which keeps rows together on a slightly tilted page.
- **Light to run.** The trained models are exported to ONNX and run on a CPU with ONNX Runtime. PyTorch and Ultralytics are only needed for training.

## Quick start

Python 3.12 or newer.

```bash
pip install -r requirements.txt
pip install -e . --no-deps

python -m digitsheet download                      # trained models, 30 MB
python -m digitsheet generate --out sheet.png      # or use your own photo
python -m digitsheet predict sheet.png --out table.csv --annotated read.png
```

The CSV holds cells such as `45 (0.64)`; add `--values-only` to leave the confidences out. [notebooks/demo.ipynb](notebooks/demo.ipynb) walks through one sheet.

### Reproduce the results

```bash
python -m digitsheet evaluate                      # needs Tesseract on the PATH
pip install -r requirements-train.txt
python -m digitsheet train                         # about 1.5 hours on a laptop CPU
```

The published table is saved in [docs/results.csv](docs/results.csv). Retraining on another machine gives slightly different models.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run offline in seconds, using printed digits and tiny stand-in models.

## Limitations

- **Digits and decimal points only.** Words, arrows and signs such as − or ± are read as digits. Check any page that has headings.
- **Handwriting styles.** MNIST is mostly American handwriting. A 1 with a long upstroke, common in Europe, can be read as a 7.
- **Layout.** Pages tilted by more than a few degrees, or with sloping rows, can end up with broken rows. Merged cells are not supported.
- **Confidence is not a probability.** It is the mean score of the characters, and wrong readings can score high.

## Differences from the dissertation

The dissertation trained larger YOLOv8 models on photographed laboratory pages and also recognised signs. Those pages and weights are not published, so this version uses generated sheets, the smallest YOLOv8 model, and digits with decimal points only. The pipeline, the tests, the evaluation and the command line are new.

## Licence

My code is [MIT](LICENSE). The two YOLO models were trained with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0; Ultralytics applies that licence to models trained with it, so check its terms before using the weights in a product. MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges.
