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
| [CommonsenseQA, test (1.221)](results/commonsenseqa/lambda1/metrics.csv) | Qwen2.5-1.5B | 6.000 | 79,20 | 79,03 | — |
| [CommonsenseQA, iç test (740)](results/commonsenseqa/e12/metrics.csv) | Qwen2.5-1.5B | 8.000 | 77,84 | — | 77,30 |
| [CommonsenseQA, doğrulama (1.000)](results/commonsenseqa/qwen35/summary.csv) | Qwen3.5-4B | 6.000 | 82,00 | 81,80 | 81,73 |
| [CommonsenseQA, doğrulama (1.000)](results/commonsenseqa/qwen35/summary.csv) | Qwen3.5-9B | 6.000 | 85,20 | 84,87 | 85,13 |
| [CommonsenseQA, test (1.221)](results/commonsenseqa/qwen35/test/summary.csv) | Qwen3.5-4B | 6.000 | 84,28 | 84,17 | 84,19 |
| [CommonsenseQA, test (1.221)](results/commonsenseqa/qwen35/test/summary.csv) | Qwen3.5-9B | 6.000 | 86,32 | 85,91 | 86,10 |
| [ARC-Easy, test (2.360)](results/arc/test/summary.csv) | Qwen2.5-1.5B | 2.227 | 90,56 | 90,42 | 90,59 |

**Eğitim** sorularıyla adaptörleri eğittik. **Doğrulama** sorularıyla yöntemleri ve ayarları karşılaştırdık. **Test** sorularında ayarlar sabitken başarıyı ölçtük.

CommonsenseQA’nın resmî test cevapları açık olmadığı için resmî doğrulama bölümünü (1.221 soru) proje testi olarak kullandık. Üç model için aynı 6.000 eğitim ve 1.000 doğrulama sorusunu veri kümesinin eğitim bölümünden ayırdık. Qwen3.5’i test ederken aynı 1.221 sorudaki Qwen2.5 sonuçlarını biliyorduk. Qwen2.5’in E12 deneyinde eğitime 2.000 soru ekledik ve kalan 740 soruyu ayrı bir iç test için sakladık.

İlk satır tek ölçümü, diğerleri üç tohum grubunun ortalamasını gösterir. ARC-Easy’de E6, E3’ü 0,03 yüzde puan geçti. [Farkın %95 güven aralığı](results/arc/test/paired.csv) −0,11 ile +0,18 puandı.

[Qwen3.5 test tablosunda](results/commonsenseqa/qwen35/test/summary.csv) temel model ve tek adaptör sonuçları da yer alıyor. [E4 ve E6’nın E3’e göre farklarını](results/commonsenseqa/qwen35/test/paired.csv) aynı sorularda eşlenmiş olarak hesapladık.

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

Ana deney 6.000 eğitim ve 1.000 doğrulama sorusu kullanır. E0 temel model, E1 tek adaptör ve E2 üç tur eğitilmiş tek adaptördür. E3 ve E4’te üç adaptör birer tur eğitilir. `final` ayarları sabitler ve resmî doğrulama bölümündeki 1.221 soruyu puanlar. Resmî test etiketleri açık değildir.

### ARC-Easy

```bash
python -m lora prepare arc
python -m lora run arc
```

Dört seçenekli alt kümede 2.227 eğitim, 567 doğrulama ve 2.360 test sorusu var. Test, üç gruptaki 21 adaptör sabitlendikten sonra otomatik çalışır. Kayıtlı tahminleri eğitim yapmadan değerlendirmek için `python -m lora report arc` kullanın.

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
