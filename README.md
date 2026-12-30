# Hata Odaklı Ardışık LoRA Eğitimi

Ali Kaya, Yıldız Teknik Üniversitesi, BLM5109 Kolektif Öğrenme

[IEEE raporu](docs/rapor.pdf) | [Sunum](docs/sunum.pdf) | [ARC-Easy analizi](docs/arc_easy.md) | [Sonuç tabloları](results/)

Bir LoRA adaptörünün yanlış yanıtladığı sorulara sonraki adaptörün eğitiminde daha fazla ağırlık verdik. Bu yaklaşımı aynı temel modelden başlayan üç bağımsız adaptörle karşılaştırdık. Eğitim iki veri kümesinde de temel modelin test doğruluğunu artırdı. Hatalara daha fazla ağırlık vermek bağımsız üçlüye karşı tutarlı bir üstünlük sağlamadı.

## Test sonuçları

Doğruluklar yüzde cinsindendir. **E0** LoRA öncesi temel modeli, **E3** bağımsız üçlüyü gösterir. Hata odaklı üçlülerde katsayı **E4** için 1, **E6** için 0,5’tir. Kalın değerler her satırdaki en yüksek doğruluğu, çizgi ise ölçüm yapılmadığını gösterir.

| Model | Veri kümesi | Eğitim | Test | E0 | E3 | E4 | E6 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | CommonsenseQA | 6.000 | [1.221](results/commonsenseqa/lambda1/metrics.csv) | 69,62 | **79,20** | 79,03 | — |
| Qwen3.5-4B | CommonsenseQA | 6.000 | [1.221](results/commonsenseqa/qwen35/test/summary.csv) | 76,09 | **84,28** | 84,17 | 84,19 |
| Qwen3.5-9B | CommonsenseQA | 6.000 | [1.221](results/commonsenseqa/qwen35/test/summary.csv) | 79,69 | **86,32** | 85,91 | 86,10 |
| Qwen2.5-1.5B | CommonsenseQA (E12) | 8.000 | [740](results/commonsenseqa/e12/metrics.csv) | — | **77,84** | — | 77,30 |
| Qwen2.5-1.5B | ARC-Easy | 2.227 | [2.360](results/arc/test/summary.csv) | 88,64 | 90,56 | 90,42 | **90,59** |

Eğitim ve test sütunları soru sayısını verir. Test sütunundaki bağlantılar ölçüm tablolarını açar. E0 ve ilk satırdaki üçlüler tek ölçümdür. Diğer üçlüler için üç tohum grubunun ortalamasını aldık.

CommonsenseQA’da tüm modellerde üçlüler arasında en yüksek doğruluğu E3 elde etti. ARC-Easy’de E6, E3’ü 0,03 yüzde puan geçti. [Farkın %95 güven aralığı](results/arc/test/paired.csv) −0,11 ile +0,18 puan olduğu için bu küçük fark yöntemlerden birinin üstünlüğünü göstermiyor.

### Soruları nasıl ayırdık?

- **CommonsenseQA.** Üç modeli aynı 6.000 soruyla eğittik. Ayarları karşılaştırmak için 1.000 ayrı soru kullandık. Resmî testin cevapları açık olmadığı için resmî doğrulama bölümündeki 1.221 soruyu proje testi olarak kullandık. Qwen3.5’i test ederken aynı sorulardaki Qwen2.5 sonuçlarını biliyorduk.
- **E12 testi.** Qwen2.5 için eğitim kümesine 2.000 soru ekledik. Doğrulama kümesini koruduk. Eğitim bölümünden ayırdığımız 740 soruyu yalnızca testte kullandık. Sorular değiştiği için iki test arasındaki fark ek eğitimin etkisini tek başına göstermez.
- **ARC-Easy.** Dört seçenekli soruları seçip tekrarları çıkardık. Resmî bölümlerde 2.227 eğitim, 567 doğrulama ve 2.360 test sorusu kaldı.

### Qwen3.5 doğrulama sonuçları

Aşağıdaki doğruluklar, yöntemleri karşılaştırmak için kullandığımız 1.000 soruya aittir.

| Model | Doğrulama | E3 (%) | E4 (%) | E6 (%) |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | [1.000](results/commonsenseqa/qwen35/summary.csv) | 82,00 | 81,80 | 81,73 |
| Qwen3.5-9B | [1.000](results/commonsenseqa/qwen35/summary.csv) | 85,20 | 84,87 | 85,13 |

[Qwen3.5 test farkları ve güven aralıkları](results/commonsenseqa/qwen35/test/paired.csv)

## Yöntem

A tüm soruları eşit ağırlıkla öğrenir. B için A’nın, C için A ve B’nin eğitim hataları kullanılır. Bir sorunun ham ağırlığı `1 + λ × hata oranı` olur. Örneğin λ = 1 olduğunda C için önceki iki adaptörün kaçırdığı soru 2, yalnız birinin kaçırdığı soru 1,5 ağırlık alır. Ağırlıkların ortalaması 1 olacak şekilde ölçeklenir.

Her adaptör aynı sabit temel modelden başlar. Son kararda üç adaptörün her şık için verdiği olasılıklar ortalanır. En yüksek ortalamaya sahip şık seçilir.

## Çalıştırma

Yayımlanan tabloları Python 3.10 ile görüntülemek için depo kökünde `python -m lora results` çalıştırın. Bu komut ek paket veya GPU gerektirmez.

Eğitim için BF16 destekli NVIDIA GPU, uyumlu sürücü, `curl` ve `sha256sum` gerekir. Deneyler Linux, Python 3.10 ve RTX 4080 SUPER (16 GB) ile yürütüldü.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -q
python -m lora --help
```

### CommonsenseQA

```bash
python -m lora prepare commonsenseqa
python -m lora smoke
python -m lora run commonsenseqa
python -m lora final commonsenseqa
```

Ana deney 6.000 eğitim ve 1.000 doğrulama sorusu kullanır. E0 temel model, E1 tek adaptör ve E2 üç tur eğitilmiş tek adaptördür. E3 ve E4’te üç adaptör birer tur eğitilir. `final` ayarları sabitler ve resmî doğrulama bölümündeki 1.221 soruyu puanlar. Resmî test etiketleri açık değildir.

### Qwen3.5

```bash
python -m lora prepare qwen35
python -m lora run qwen35
python -m lora final qwen35
```

Her iki modelin eğitim ve doğrulama kayıtları ile adaptörleri hazırsa yalnızca son komutu çalıştırın.

### ARC-Easy

```bash
python -m lora prepare arc
python -m lora run arc
```

Dört seçenekli alt kümede 2.227 eğitim, 567 doğrulama ve 2.360 test sorusu var. Test, üç gruptaki 21 adaptör sabitlendikten sonra otomatik çalışır. Kayıtlı tahminleri eğitim yapmadan değerlendirmek için `python -m lora report arc` kullanın.

[Diğer deneyler ve yeniden üretim](docs/deneyler.md) | [Araştırma notları](docs/literatur.md)

## Dizinler

| Dizin | İçerik |
| --- | --- |
| [lora/](lora/) | Veri hazırlama, eğitim, değerlendirme ve komut satırı |
| [configs/](configs/) | Model sürümleri, eğitim ayarları ve dosya özetleri |
| [tests/](tests/) | Birim testleri ve yerel çıktılarla çalışan kontroller |
| [results/](results/) | Rapordaki sonuçların CSV kopyaları |
| [docs/](docs/) | Rapor, sunum, Typst kaynakları ve deney notları |

Yeni çalışmalar `runs/` altına yazılır. Ham veri, model ağırlıkları, eğitim kayıtları ve soru bazlı tahminler yerel kalır.


## Veri kümeleri

- [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa), günlük bilgi gerektiren beş seçenekli sorular. [Kullanılan sürüm](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155)
- [AI2 Reasoning Challenge (ARC-Easy)](https://huggingface.co/datasets/allenai/ai2_arc), fen bilgisi soruları. [Kullanılan sürüm ve ARC-Easy dosyaları](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy)
