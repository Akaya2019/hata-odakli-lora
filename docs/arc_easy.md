# ARC-Easy üzerinde hata odaklı LoRA eğitimi

28 Aralık 2026 · Qwen2.5-1.5B-Instruct · RTX 4080 SUPER

Hata katsayısı 0,5 olan üçlü (E6), 2.360 test sorusunda temel modelden ortalama 46 soru fazla bildi. Aynı eğitim bütçesine sahip bağımsız üçlüyle (E3) karşılaştırıldığında ise ilk tekrarda bir doğru geride kaldı, sonraki iki tekrarda bir ve iki doğru öne geçti.

## Veri seçimi

[OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) 4.957 eğitim ve 500 test sorusu içeriyor. [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc/blob/main/README.md) 2.251 eğitim ve 2.376 test sorusuyla küçük farkları daha fazla soruda değerlendirmeye olanak verdiği için seçildi. Her iki küme de dersin asgari büyüklük koşullarını sağlıyor.

| Resmî bölüm | Ham | Dört şık dışı | Tekrar | Kullanılan |
|---|---:|---:|---:|---:|
| Eğitim | 2.251 | 10 | 14 | 2.227 |
| Geliştirme | 570 | 3 | 0 | 567 |
| Test | 2.376 | 11 | 5 | 2.360 |

Sayısal seçenekler sırası korunarak A–D biçimine çevrildi. Kimlik ve standartlaştırılmış soru metnine göre tekrarlar ayıklanırken teste öncelik verildi. Sonuçlar dört seçenekli temizlenmiş alt kümeye aittir.

## Deney düzeni

Üç grupta A, B, C için sırasıyla 42–44, 52–54, 62–64 tohumları kullanıldı. E1 her grubun A adaptörüdür. E3, E4 ve E6 aynı A'yı paylaşır. E3'te tüm sorular eşit ağırlıktadır. E4 ve E6'da soru ağırlığı önceki adaptörlerin hata oranı ile artar. Ağırlıklar ortalamaları 1 olacak şekilde ölçeklenir. Karar, her şıkkın üç adaptördeki olasılık ortalamasına dayanır.

Tüm adaptörlerde BF16, rank 8, alfa 16, dropout 0,05, q_proj ve v_proj, sabit öğrenme oranı 0,0001 ve etkin batch 16 kullanıldı. Her adaptör bir turda 140 güncelleme aldı. Testten önce 21 adaptörün ve geliştirme tahminlerinin dosya özetleri kaydedildi. E0 tek bir ortak ölçümdür.

## Sonuçlar

| Yöntem | Geliştirme (%) | Test 42–44 | 52–54 | 62–64 | Test ortalama ± SS (%) | Makro F1 |
|---|---:|---:|---:|---:|---:|---:|
| E0 temel | 86,07 | 2.092 | — | — | 88,64 | 0,8865 |
| E1 tek LoRA | 89,77 | 2.140 | 2.137 | 2.136 | 90,58 ± 0,09 | 0,9057 |
| E3 bağımsız | 90,01 | 2.144 | 2.137 | 2.131 | 90,56 ± 0,28 | 0,9056 |
| E4 hata odaklı, λ = 1 | 89,36 | 2.137 | 2.134 | 2.131 | 90,42 ± 0,13 | 0,9042 |
| E6 hata odaklı, λ = 0,5 | 89,65 | 2.143 | 2.138 | 2.133 | 90,59 ± 0,21 | 0,9059 |

Üç orta sütun testteki doğru sayılarını verir. Standart sapma üç tohum grubundan hesaplandı. Farklarda yuvarlanmamış doğruluklar kullanıldı.

| Test karşılaştırması | Fark (yüzde puan) | %95 güven aralığı |
|---|---:|---:|
| E4 − E3 (birincil) | −0,14 | −0,31 ile +0,03 |
| E6 − E3 (ikincil) | +0,03 | −0,11 ile +0,18 |
| E6 − E0 | +1,95 | +1,09 ile +2,84 |
| E6 − E1 | +0,01 | −0,28 ile +0,31 |

Üç tekrar boyunca E6, E3’ün yanlış yanıtladığı 12 soruyu doğru yanıtladı. Buna karşılık E3’ün doğru yanıtladığı 10 soruda yanıldı. Bu sayılarda aynı soru farklı tekrarlarda yeniden sayılabilir. E6'nın test ortalaması en yüksek olsa da geliştirmede E3 öndeydi. Soru düzeyinde 20.000 eşlenmiş bootstrap örnekleminde aynı sorunun üç gruptaki sonuçları birlikte tutuldu. Aralıklar bu tohum gruplarına koşulludur. Çoklu karşılaştırma düzeltmesi uygulanmadı. Her iki hata katsayısında da E3 ile farkın aralığı sıfırı içeriyor.

Tek LoRA'nın ortalama eğitim süresi 29,2 saniye, E3'ün 84,2 saniye ve E6'nın yeniden puanlama dahil 107,5 saniyeydi. Testte soru başına çıkarım E1 için 5,4 ms ve E6 için 16,1 ms sürdü. Bu veri kümesinde maliyet öncelikliyse E1 makul bir seçimdir.

[Yeniden çalıştırma](../README.md#arc-easy) · [Test ölçümleri](../results/arc/test/metrics.csv) · [Eşlenmiş farklar](../results/arc/test/paired.csv) · [Geliştirme](../results/arc/dev/summary.csv)
