# Hata Odaklı Ardışık LoRA Eğitimi

Ali Kaya · Yıldız Teknik Üniversitesi · BLM5109 Kolektif Öğrenme

[IEEE raporu](docs/rapor.pdf) · [Sunum](docs/sunum.pdf) · [ARC-Easy analizi](docs/arc_easy.md) · [Sonuç tabloları](results/)

Bir adaptörün yanlış cevapladığı sorulara sonraki eğitimde daha fazla ağırlık verdik. Bu yöntemi aynı temel modelden başlayan üç bağımsız LoRA adaptörüyle karşılaştırdık. İki veri kümesinde de eğitim doğruluğu artırdı. Hatalara ağırlık vermenin ek faydası ise tutarlı değildi.

## Sonuçlar

Depoyu indirdikten sonra Python 3.10 ile sonuçları görmek için ek paket veya GPU gerekmez.

```bash
python -m lora results
```

E3 bağımsız üçlüdür. E4 ve E6’da hata katsayısı sırasıyla 1 ve 0,5’tir. Tablodaki doğruluklar yüzde cinsindendir.

| Veri ve değerlendirme | Model | Eğitim sorusu | E3 | E4 | E6 |
| --- | --- | ---: | ---: | ---: | ---: |
| [CommonsenseQA, resmî doğrulama (1.221)](results/commonsenseqa/lambda1/metrics.csv) | Qwen2.5-1.5B | 6.000 | 79,20 | 79,03 | — |
| [CommonsenseQA, iç test (740)](results/commonsenseqa/e12/metrics.csv) | Qwen2.5-1.5B | 8.000 | 77,84 | — | 77,30 |
| [CommonsenseQA, geliştirme (1.000)](results/commonsenseqa/qwen35/summary.csv) | Qwen3.5-4B | 6.000 | 82,00 | 81,80 | 81,73 |
| [CommonsenseQA, geliştirme (1.000)](results/commonsenseqa/qwen35/summary.csv) | Qwen3.5-9B | 6.000 | 85,20 | 84,87 | 85,13 |
| [ARC-Easy, test (2.360)](results/arc/test/summary.csv) | Qwen2.5-1.5B | 2.227 | 90,56 | 90,42 | 90,59 |

CommonsenseQA’da yöntem seçimi için eğitim bölümünden 1.000 soru ayırdık. İlk deneyin son ölçümünde resmî doğrulama kümesini kullandık. İkinci deneyde 6.000 eğitim sorusuna 2.000 soru ekledik. Eğitim bölümünden kalan 740 soruyu yalnızca iç testte kullandık. Resmî testin cevap anahtarı açık olmadığı için o bölümde doğruluk hesaplamadık.

İlk satır tek koşuyu, diğerleri üç tohum grubunun ortalamasını gösterir. Qwen3.5 sonuçları geliştirme kümesine aittir. ARC-Easy’de E6, E3’ü 0,03 yüzde puan geçti. [Farkın %95 güven aralığı](results/arc/test/paired.csv) −0,11 ile +0,18 puandı.

## Yöntem

A tüm soruları eşit ağırlıkla öğrenir. B için A’nın, C için A ve B’nin eğitim hataları kullanılır. Bir sorunun ham ağırlığı `1 + λ × hata oranı` olur. Örneğin λ = 1 olduğunda C için önceki iki adaptörün kaçırdığı soru 2, yalnız birinin kaçırdığı soru 1,5 ağırlık alır. Ağırlıkların ortalaması 1 olacak şekilde ölçeklenir.

Her adaptör aynı sabit temel modelden başlar. Son kararda üç adaptörün her şık için verdiği olasılıklar ortalanır. En yüksek ortalamaya sahip şık seçilir.

## Çalıştırma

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

Ana deney 6.000 eğitim ve 1.000 geliştirme sorusu kullanır. E0 temel model, E1 tek adaptör ve E2 üç tur eğitilmiş tek adaptördür. E3 ve E4’te üç adaptör birer tur eğitilir. `final` ayarları sabitler ve resmî doğrulama bölümündeki 1.221 soruyu puanlar. Resmî test etiketleri açık değildir.

### ARC-Easy

```bash
python -m lora prepare arc
python -m lora run arc
```

Dört seçenekli alt kümede 2.227 eğitim, 567 geliştirme ve 2.360 test sorusu var. Test, üç gruptaki 21 adaptör sabitlendikten sonra otomatik çalışır. Kayıtlı tahminleri eğitim yapmadan değerlendirmek için `python -m lora report arc` kullanın.

[Diğer deneyler ve yeniden üretim](docs/deneyler.md) · [Araştırma notları](docs/literatur.md)

## Dizinler

| Dizin | İçerik |
| --- | --- |
| [lora/](lora/) | Veri hazırlama, eğitim, değerlendirme ve komut satırı |
| [configs/](configs/) | Model sürümleri, eğitim ayarları ve dosya özetleri |
| [tests/](tests/) | Birim testleri ve yerel çıktılarla çalışan kontroller |
| [results/](results/) | Rapordaki sonuçların CSV kopyaları |
| [docs/](docs/) | Rapor, sunum, Typst kaynakları ve deney notları |

Yeni çalışmalar `runs/` altına yazılır. Ham veri, model ağırlıkları, eğitim kayıtları ve soru bazlı tahminler yerel kalır.
