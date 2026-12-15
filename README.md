# Doğal Dil İşleme ile Türkçe Şikayet Sınıflandırma 📝

Bu proje, Türkçe e-ticaret ve müşteri yorumlarında bir şikayet veya sorun bildirimi bulunup bulunmadığını tespit eden ikili bir sınıflandırma (*Şikayet* / *Şikayet Değil*) çalışmasıdır. Kısa yorumlar ve uzun şikayet platformu metinlerinden oluşan gürültülü veriler üzerinde Doğal Dil İşleme (NLP) teknikleri uygulanmış, geleneksel makine öğrenmesi algoritmaları ile önceden eğitilmiş Transformer modelleri karşılaştırılmıştır.

## 📊 Veri Seti
Projede Hugging Face üzerinde paylaşılan [nanelimon/complaint-classification-dataset](https://huggingface.co/datasets/nanelimon/complaint-classification-dataset) veri setinden 3.000 kayıtlık bir örneklem kullanılmıştır.

## ⚙️ Proje Adımları ve Görselleştirmeler

### 1. Keşifsel Veri Analizi (EDA)
Veri setindeki sınıf dengesizliği ve metin uzunlukları incelenmiştir. Şikayet metinlerinin, şikayet olmayan metinlere göre belirgin şekilde daha uzun olduğu gözlemlenmiştir.

<img width="584" height="384" alt="image" src="https://github.com/user-attachments/assets/8fbb8b4f-c315-4c77-8a07-4b2ffb606873" />

<img width="1384" height="484" alt="image" src="https://github.com/user-attachments/assets/457446c5-b2e4-41af-a9e6-7de94b90edca" />

### 2. Metin Ön İşleme ve Normalizasyon
Türkçenin eklemeli yapısına uygun olarak Stanza ile lemmatizasyon (kök bulma) yapılmış, özel karakterler ve sayılar Regex ile temizlenmiştir. Özellikle şikayet tespiti için kritik olan **olumsuzluk bildiren fiiller** `Polarity=Neg` etiketiyle tespit edilip `_değil` ekiyle işaretlenmiştir (Örn: *beğenmedim* -> *beğen_değil*).

<img width="477" height="304" alt="image" src="https://github.com/user-attachments/assets/419e1c29-cc38-41fa-a0b6-a2fd45da7027" />

### 3. Metin Görselleştirme
Ön işleme öncesi ve sonrası en sık geçen kelimelerin analizi kelime bulutları ve N-gram (Unigram/Bigram) analizleriyle görselleştirilmiştir.

<img width="1384" height="495" alt="image" src="https://github.com/user-attachments/assets/48bd0490-9d8a-4b35-9355-819e93cc9664" />

<img width="833" height="684" alt="image" src="https://github.com/user-attachments/assets/d1029ba6-5ad3-49a2-86ae-5290d60812a5" />

### 4. Dilbilgisel Çözümleme ve NER
Metinlerdeki evrensel sözcük türleri (UPOS) dağılımları ve bağımlılık ilişkileri çıkarılmıştır. Ek olarak, `savasy/bert-base-turkish-ner-cased` modeli ile Adlandırılmış Varlık Tanıma (NER) işlemi yapılmış, marka ve kurum adları tespit edilmiştir.

<img width="1184" height="584" alt="image" src="https://github.com/user-attachments/assets/98c5faf2-bcb6-4575-880f-5e3d6823270c" />

### 5. Metin Temsilleri
Temizlenmiş metinler BoW (Bag of Words) ve TF-IDF matrislerine dönüştürülmüştür. Ayrıca **Word2Vec (Skip-gram)** modeli eğitilerek kelimelerin uzaysal bağlamları incelenmiştir.

<img width="831" height="683" alt="image" src="https://github.com/user-attachments/assets/34dd67e2-39c8-4869-94e3-34f49c240690" />

### 6. Sınıflandırma Modelleri
BoW ve TF-IDF temsilleri kullanılarak Naive Bayes, Lojistik Regresyon ve Doğrusal SVM modelleri eğitilmiştir. Modeller **Macro-F1** skoru ile değerlendirilmiştir.

<img width="984" height="584" alt="image" src="https://github.com/user-attachments/assets/8337323e-31a3-4cbb-8b5d-0d2c43533499" />

<img width="568" height="484" alt="image" src="https://github.com/user-attachments/assets/7a0d6759-88ba-4ff8-81b5-0becb72254c0" />

### 7. Transformer: BERTurk ile Karşılaştırma
### Dikkat Haritaları (Attention Maps)
Önceden eğitilmiş BERTurk modelinin 12. katmanındaki (son katman) çok başlı dikkat (multi-head attention) ağırlıkları görselleştirilerek modelin kelimeler arası ilişkilere nasıl odaklandığı incelenmiştir:

*   **Başlık 0 (Head 0):** Ağırlıklı olarak cümleyi sonlandıran `[SEP]` tokenine odaklanmaktadır (attention sink etkisi). Model, cümlenin sınırlarını bu başlık üzerinden takip eder.
*   **Başlık 1 (Head 1):** Cümle içindeki anlamsal (semantik) ilişkilere odaklanır. Örneğin *"iade"* ile *"talep"* kelimeleri veya *"Kargo"* ile *"gecik"* arasındaki güçlü bağlamsal ilişkiyi açıkça yakalamaktadır.
*   **Ortalama Tüm Başlıklar:** Son katmandaki 12 başlığın ortalaması alındığında, çok başlıklı dikkatin farklı ilişkileri ayrı başlıklara dağıttığı ve modelin metnin genel yapısını başarıyla çözümlediği görülmektedir.

<img width="1764" height="484" alt="image" src="https://github.com/user-attachments/assets/8bd0bb9c-2f93-4e96-83bc-f8cb66f846aa" />

Önceden eğitilmiş `dbmdz/bert-base-turkish-cased` (BERTurk) modeli, ağırlıkları güncellenmeden (fine-tuning yapılmadan) sadece özellik çıkarıcı olarak kullanılmış ve `[CLS]` token temsilleri Lojistik Regresyon ile sınıflandırılmıştır.

<img width="784" height="484" alt="image" src="https://github.com/user-attachments/assets/b266ffa7-eeff-4ff0-bb77-de12500df9e6" />

## 🏆 Sonuçlar
- Geleneksel modeller arasında en iyi sonucu **Doğrusal SVM + TF-IDF** (Macro-F1: ~0.94) kombinasyonu vermiştir.
- **BERTurk** modeli, fine-tuning yapılmamasına rağmen sadece bağlamsal `[CLS]` gömmeleri ile TF-IDF modelini aynı alt kümede geride bırakmayı başarmıştır.

## 🛠️ Kullanılan Teknolojiler
- `pandas`, `numpy`, `matplotlib`, `seaborn`
- `nltk`, `stanza`, `snowballstemmer`, `wordcloud`
- `scikit-learn`, `gensim` (Word2Vec)
- `transformers`, `torch`, `datasets` (Hugging Face)
