# Araştırma notları

## Yakın çalışmalar

- [Hu ve ark., LoRA](https://arxiv.org/abs/2106.09685) temel ağırlıkları dondurup düşük dereceli matrisleri öğrenir. Burada her tur aynı Qwen ağırlıklarına kendi güncellemesini ekler. A'nın öğrendiği matrisler B'nin başlangıcına taşınmaz.
- [Efficient Ensemble for Fine-tuning Language Models on Multiple Datasets](https://arxiv.org/abs/2505.21930) ve [yazarların kodu](https://github.com/VirtuosoResearch/EnsembleLoRA) görevleri gruplar, yüksek eğitim hatalı gruplara ek adaptör ayırır. Özellikle Ek A.2'deki AdaBoost uzantısında hatalı örneklerin ağırlıkları üstel olarak güncellenir. Yeniden ağırlıklandırmanın kendisi için yenilik iddiası yoktur.
- [Zhang ve ark., XGBLoRA](https://arxiv.org/abs/2410.19694) ardışık düşük dereceli güncellemeleri modele birleştirir. Burada parametreler ayrı kalır. Her adaptör, CommonsenseQA’da beş, ARC-Easy’de dört seçenek için olasılık üretir.
- [Talmor ve ark., CommonsenseQA](https://aclanthology.org/N19-1421/) kavramlar arasındaki günlük bilgi ilişkilerini ölçer. Yayındaki toplam ile dağıtılan sürüm farklı olabildiğinden burada Parquet satırları esas alındı.

## Hangi karşılaştırma neyi ölçüyor?

Üç bağımsız adaptörün ortalaması (E3) tek adaptörden (E1) daha iyi sonuç verdiğinde bunun bir nedeni de eğitim bütçesi olabilir. E1 her soruyu bir kez görür. E3’te aynı soruyu üç farklı adaptör görür. Bu yüzden CommonsenseQA’da bir adaptörü üç tur eğiterek E2’yi de ölçtük.

Hata ağırlıklandırmasının etkisini ölçmek için E4 ve E6’yı E3 ile karşılaştırdık. Üç yöntemde de aynı başlangıç değerlerini, soru sırasını ve güncelleme sayısını kullandık. E4 ve E6’da ilk iki adaptörün eğitim sorularını yeniden yanıtlaması gerektiğinden süreleri farklıydı.

## CommonsenseQA

[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) Apache 2.0, [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155) kartı MIT. Her iki sürüm açık erişimli. Öğretici modele veya ücretli API'ye ihtiyaç yok. İngilizce yönerge ve beş kısa seçenek, üretim uzunluğu ve serbest yanıt ayrıştırması gibi değişkenleri ortadan kaldırıyor. Modelin ön eğitimde bu açık veriyle karşılaşmış olması dışlanamaz.

Gerçek sütunlar `id`, `question`, `question_concept`, `choices` (label, text) ve `answerKey`. Resmî eğitimde 9.741, validation bölümünde 1.221, testte 1.140 satır var. Testin tüm cevapları boş. Modelin son gizli durumundan yalnız ilgili beş çıktı satırını hesaplamak tam sözlük logitlerini tutma maliyetini azaltır. Ölçüm seçeneklerle sınırlıdır, kalibre edilmiş güven veya serbest yanıt yeteneği ölçmez.

## ARC-Easy

[ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy) fen sorularında aynı kuralı sınamak için kullanıldı. Sayıyla etiketlenmiş seçenekleri sıralarını değiştirmeden A–D harflerine eşledik. [Veri temizliği ve test sonuçları](arc_easy.md) dört seçenekli alt kümeye aittir. İki veri kümesinde eğitim sorusu sayısı da değiştiği için sonuçlar arasındaki farkı yalnızca konuya bağlayamayız.

## Sınırlar

A ve B daha önce gördükleri eğitim sorularını yeniden yanıtlıyor. Bu nedenle eğitimdeki hata oranı yeni sorularda karşılaşılacak güçlüğü olduğundan düşük gösterebilir. E9’da bu olasılığı incelemek için her sorunun hata bilgisini o soruyla eğitilmemiş yardımcı adaptörlerden aldık.

İki adaptörün de yanıldığı bir soruda seçenekler belirsiz olabilir. Kullandığımız formül ham ağırlığı en fazla 1 + λ ile sınırlar. Bu sınırın olası etiket hatalarının etkisini ne kadar azalttığını ayrıca ölçmedik.
