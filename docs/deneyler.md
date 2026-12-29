# Deneyleri yeniden çalıştırma

Komutları depo kökünde [kurulumdan](../README.md#çalıştırma) sonra çalıştırın. Ana model [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), veri kaynakları [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) ve [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc). Sabit sürümler ve doğrulama dosyaları [configs](../configs/) dizininde bulunur.

## CommonsenseQA ek deneyleri

Önce ana CommonsenseQA deneyini tamamlayın. Aşağıdaki sırada her adım önceki aşamaların kayıtlarını kullanabilir. Her satırı ayrı çalıştırabilirsiniz.

```bash
python -m lora run variants
python -m lora run seeds
python -m lora run expanded
python -m lora final expanded
python -m lora run crossfit
python -m lora run stacking
python -m lora run capacity
```

| Komut | Amaç |
| --- | --- |
| variants | E6–E8 için katsayıyı ve hata tanımını değiştirme |
| seeds | E10 ile E3, E4 ve E6’yı 42–44, 52–54 ve 62–64 gruplarında karşılaştırma |
| expanded | E12 için eğitim verisini 8.000 soruya çıkarma, son değerlendirmede 740 ayrı soru kullanma |
| crossfit | E9’da her sorunun hatasını o soruyu görmeyen adaptörlerle hesaplama |
| stacking | E11’de kayıtlı tahminlerden beş katlı çapraz doğrulamayla ağırlık seçme |
| capacity | E13’te LoRA rank değerini 8’den 16’ya çıkarma |

## Qwen3.5

```bash
python -m lora prepare qwen35
python -m lora run qwen35
```

[4B ve 9B](../configs/q35.json) aynı 1.000 geliştirme sorusuyla değerlendirilir. 4B için BF16 LoRA, 9B için 4 bit NF4 QLoRA kullanılır. Üçlüler üç farklı başlangıçla tekrarlanır. E2 yalnızca 42 tohumu ile çalışır.

## Kayıtlı sonuçlar

`python -m lora report seeds` gibi komutlar eğitim yapmadan yerel tahminleri okur. Tüm deneyler tamamlandığında `python -m lora plots` grafikleri üretir. [CSV özetleri](../results/) bu işlemler için gereken soru bazlı tahminleri içermez. `python -m unittest -q` eksik deney verisine bağlı kontrolleri atlar.

Aynı ayarlarla kesilen eğitime devam etmek için ilgili komutu tekrarlayın. Kaynak dosyaları son değerlendirmeden önce kaydedilen özetlerle karşılaştırılır. Eski dizin yapısıyla oluşturulmuş kilitli koşuların birebir doğrulaması için [özgün kod sürümünü](https://github.com/Akaya2019/hata-odakli-lora/tree/4455935fe73139e081eff1c9f784a92dee4f005f) ayrı bir dizinde kullanın. Yeni eğitimleri temiz bir çalışma dizininde başlatın.

## Belgeler

Liberation yazı tiplerinin kurulu olduğu bir ortamda PDF’leri yeniden üretmek için aşağıdaki komutları kullanın. Tablolar ve grafikler raporun hazırlandığı tarihteki sonuçları gösterir.

```bash
python -c 'import typst; typst.compile("docs/rapor.typ", output="docs/rapor.pdf", pdf_tags=False)'
python -c 'import typst; typst.compile("docs/sunum.typ", output="docs/sunum.pdf", pdf_tags=False)'
```

[IEEE şablonu lisansı](ieee/LICENSE)
