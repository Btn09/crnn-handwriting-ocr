# Handwriting Recognition with CRNN and a Trigram Language Model

**English** | [Türkçe](README.tr.md)

A CRNN (convolutional recurrent neural network) that reads handwritten English text, trained on the IAM Handwriting
Database. The raw model output is decoded with beam search and then corrected with a spell checker whose candidates are
ranked by word, bigram and trigram counts from the IAM texts.

- **Model:** 3 convolution layers (feature extraction) + a bidirectional LSTM (sequence modeling), trained with CTC loss,
  so no character-level alignment is needed
- **Two-stage training:** first on single words (128x32 images), then the same weights are fine-tuned on full lines
  (512x32 images)
- **Post-processing:** beam search (beam 3), then spell checker candidates are scored with word, bigram and trigram counts
- **Demo:** a Gradio interface that reads a handwriting photo and shows the raw and corrected output side by side

## Data

[IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database), the Kaggle copies I used:

- Words: [IAM Word Dataset](https://www.kaggle.com/datasets/ngkinwang/iam-dataset), for the first training stage
- Lines: [IAM Handwriting Dataset (Lines)](https://www.kaggle.com/datasets/sumitparsad/iam-handwritting-dataset?select=lines.tgz),
  for fine-tuning on full lines

Only words marked as correctly segmented (`ok`) in `words.txt` are used. The alphabet (`alphabet.txt`) has 79 characters:
digits, upper and lower case letters, punctuation and space.

## Results

Word model + correction, 500 words sampled at random from the IAM word list (`evaluate_model.py`):

| Metric | Value |
| --- | --- |
| Character accuracy (1 - CER) | 94.26% |
| Word accuracy (1 - WER) | 90.40% |
| Character error rate (CER) | 5.74% |
| Word error rate (WER) | 9.60% |

Since each sample is a single word, word accuracy is the same as exact match. These words were drawn from the same word
list used for training (there is no separate held-out split), so the numbers are optimistic and not comparable with results
on the official IAM test split. Evaluating on a writer-independent split is the first thing to fix.

## Running

```bash
pip install torch opencv-python numpy jiwer pyspellchecker gradio
```

Data paths are set at the top of each script.

```bash
python alphabet.py          # writes alphabet.txt
python train_words.py       # stage 1: words, saves words_model_best.pth
python train_lines.py       # stage 2: lines, starts from words_model_best.pth, saves lines_model_best.pth
python evaluate_model.py    # CER/WER on 500 random words
python testphoto.py         # reads a single line image with the line model
python app.py               # Gradio demo, http://127.0.0.1:7860
```

Both trained models (`words_model_best.pth`, `lines_model_best.pth`, 6.8 MB each) are in the repository. Training runs on the CPU.

## Files

| File | Role |
| --- | --- |
| `alphabet.py`, `alphabet.txt` | Character set |
| `prepare_words.py`, `prepare_lines.py` | Dataset classes for word and line images |
| `train_words.py`, `train_lines.py` | Two-stage training (Adam, step learning rate decay, gradient clipping) |
| `generate_trigram.py`, `predict_with_ngram.py` | N-gram counts from the IAM texts and n-gram based correction |
| `evaluate_model.py` | Beam search, correction, CER/WER |
| `testphoto.py` | Reading a single image |
| `app.py` | Gradio demo |

## Limitations

- There is no held-out evaluation; see the note under Results.
- The demo applies only the spell checker (no n-gram ranking), and photos taken with a phone look quite different from the
  scanned IAM forms, so accuracy on such photos is lower.
- The model reads a single line; a full page first needs line segmentation.

## Author

Batın Dikilitaş, Kocaeli University, Artificial Intelligence and Machine Learning
