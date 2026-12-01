# CRNN ve Trigram Dil Modeliyle El Yazısı Tanıma

[English](README.md) | **Türkçe**

İngilizce el yazısını okuyan, IAM Handwriting Database üzerinde eğitilmiş bir CRNN (evrişimli tekrarlayan sinir ağı).
Modelin ham çıktısı ışın aramasıyla (beam search) çözülüyor, sonra adayları IAM metinlerindeki kelime, ikili ve üçlü
(trigram) sayımlarına göre sıralanan bir yazım denetleyicisiyle düzeltiliyor.

- **Model:** 3 evrişim katmanı (özellik çıkarma) + çift yönlü LSTM (dizi modelleme), CTC kaybıyla eğitildi; karakter
  düzeyinde hizalama gerekmiyor
- **İki aşamalı eğitim:** önce tek kelimelerle (128x32 görüntü), sonra aynı ağırlıklar tam satırlarla (512x32 görüntü)
  ince ayarlandı
- **Son işleme:** ışın araması (genişlik 3), ardından yazım denetleyicisinin adayları kelime, ikili ve üçlü sayımlarıyla puanlanıyor
- **Demo:** el yazısı fotoğrafını okuyup ham ve düzeltilmiş sonucu yan yana gösteren Gradio arayüzü

## Veri

[IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database), kullandığım Kaggle kopyaları:

- Kelimeler: [IAM Word Dataset](https://www.kaggle.com/datasets/ngkinwang/iam-dataset), ilk eğitim aşaması için
- Satırlar: [IAM Handwriting Dataset (Lines)](https://www.kaggle.com/datasets/sumitparsad/iam-handwritting-dataset?select=lines.tgz),
  tam satırlarla ince ayar için

`words.txt` içinde doğru bölütlenmiş (`ok`) işaretli kelimeler kullanıldı. Alfabe (`alphabet.txt`) 79 karakter:
rakamlar, büyük ve küçük harfler, noktalama ve boşluk.

## Sonuçlar

Kelime modeli + düzeltme, IAM kelime listesinden rastgele seçilen 500 kelime (`evaluate_model.py`):

| Ölçüt | Değer |
| --- | --- |
| Karakter doğruluğu (1 - CER) | %94,26 |
| Kelime doğruluğu (1 - WER) | %90,40 |
| Karakter hata oranı (CER) | %5,74 |
| Kelime hata oranı (WER) | %9,60 |

Her örnek tek bir kelime olduğu için kelime doğruluğu tam eşleşme oranıyla aynı. Bu kelimeler eğitimde kullanılan
listeden seçildi (ayrı bir test bölmesi yok); bu yüzden sonuçlar iyimser ve IAM'in resmi test bölmesindeki sonuçlarla
karşılaştırılamaz. İlk düzeltilmesi gereken, yazara göre ayrılmış bir test setinde ölçmek.

## Çalıştırma

```bash
pip install torch opencv-python numpy jiwer pyspellchecker gradio
```

Veri yolları her betiğin başında tanımlı.

```bash
python alphabet.py          # alphabet.txt dosyasını yazar
python train_words.py       # 1. aşama: kelimeler, words_model_best.pth
python train_lines.py       # 2. aşama: satırlar, words_model_best.pth'den başlar, lines_model_best.pth
python evaluate_model.py    # rastgele 500 kelimede CER/WER
python testphoto.py         # tek bir satır görüntüsünü satır modeliyle okur
python app.py               # Gradio demo, http://127.0.0.1:7860
```

İki eğitilmiş model de (`words_model_best.pth`, `lines_model_best.pth`, her biri 6,8 MB) depoda. Eğitim işlemcide çalışıyor.

## Dosyalar

| Dosya | Görev |
| --- | --- |
| `alphabet.py`, `alphabet.txt` | Karakter kümesi |
| `prepare_words.py`, `prepare_lines.py` | Kelime ve satır görüntüleri için veri seti sınıfları |
| `train_words.py`, `train_lines.py` | İki aşamalı eğitim (Adam, adım adım öğrenme oranı azaltma, gradyan kırpma) |
| `generate_trigram.py`, `predict_with_ngram.py` | IAM metinlerinden n-gram sayımları ve n-gram tabanlı düzeltme |
| `evaluate_model.py` | Işın araması, düzeltme, CER/WER |
| `testphoto.py` | Tek görüntü okuma |
| `app.py` | Gradio demo |

## Sınırlamalar

- Ayrı bir test seti yok; Sonuçlar bölümündeki nota bakın.
- Demo yalnızca yazım denetleyicisini uyguluyor (n-gram sıralaması yok); telefonla çekilen fotoğraflar taranmış IAM
  formlarından oldukça farklı olduğu için bu fotoğraflarda başarı daha düşük.
- Model tek satır okuyor; tam bir sayfa için önce satırlara bölmek gerekir.

## Yazar

Batın Dikilitaş, Kocaeli Üniversitesi Yapay Zeka ve Makine Öğrenmesi
