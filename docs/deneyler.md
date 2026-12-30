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
| expanded | E12 için eğitim verisini 8.000 soruya çıkarma, testte 740 ayrı soru kullanma |
| crossfit | E9’da her sorunun hatasını o soruyu görmeyen adaptörlerle hesaplama |
| stacking | E11’de kayıtlı tahminlerden beş katlı çapraz doğrulamayla ağırlık seçme |
| capacity | E13’te LoRA rank değerini 8’den 16’ya çıkarma |

## Qwen3.5

```bash
python -m lora prepare qwen35
python -m lora run qwen35
python -m lora final qwen35
```

[4B ve 9B](../configs/q35.json) için 6.000 eğitim, 1.000 doğrulama ve 1.221 test sorusu kullanılır. 4B için BF16 LoRA, 9B için 4 bit NF4 QLoRA kullanılır. `run` eğitimle doğrulamayı yürütür. Mevcut adaptörlerle yalnızca test yapmak için `final qwen35` yeterlidir. Bu komut eğitim başlatmaz.

Test için CommonsenseQA’nın resmî doğrulama bölümünü kullanıyoruz. Resmî testin yanıtları açık değil. Aynı 1.221 soruyu Qwen2.5 ile daha önce puanladık. 740 soruluk E12 iç testi yalnızca Qwen2.5’e aittir.

Her modelde E0 ve E2 için tek ölçüm, E1 için 42, 52 ve 62 tohumları, üçlüler için 42–44, 52–54 ve 62–64 grupları kullanılır. Aynı A adaptörünü paylaşan E3, E4 ve E6 için şık olasılıklarının aritmetik ortalamasını alıyoruz. Test sırasında yöntem veya katsayı seçimi yapılmaz.

`final` veri ayrıklığını kontrol eder ve model dosyalarını doğrular. Her modelde 22 adaptör kullanır. Bellek denemesi bu sayıya dahil değildir. Ayarlar ve dosya özetleri `runs/models/comparison/q35/test/protocol.json` içinde saklanır. Kesilirse aynı komut tamamlanmış tahminleri kullanarak devam eder. [Test doğrulukları](../results/commonsenseqa/qwen35/test/summary.csv) ve [eşlenmiş farklar](../results/commonsenseqa/qwen35/test/paired.csv) aynı dizinde üretilir. `n42`, `n52` ve `n62` ilgili grubun doğru yanıt sayısını, `sd_pp` örnek standart sapmasını yüzde puan cinsinden verir. E0 için `n42` tek temel model ölçümüdür.

## Kayıtlı sonuçlar

`python -m lora report seeds` gibi komutlar eğitim yapmadan yerel tahminleri okur. Tüm deneyler tamamlandığında `python -m lora plots` grafikleri üretir. [CSV özetleri](../results/) bu işlemler için gereken soru bazlı tahminleri içermez. `python -m unittest -q` eksik deney verisine bağlı kontrolleri atlar.

Aynı ayarlarla kesilen eğitime devam etmek için ilgili komutu tekrarlayın. Kaynak dosyaları testten önce kaydedilen özetlerle karşılaştırılır. Eski dizin yapısıyla oluşturulmuş kilitli koşuların birebir doğrulaması için [özgün kod sürümünü](https://github.com/Akaya2019/hata-odakli-lora/tree/4455935fe73139e081eff1c9f784a92dee4f005f) ayrı bir dizinde kullanın. Yeni eğitimleri temiz bir çalışma dizininde başlatın.

## Belgeler

Liberation yazı tiplerinin kurulu olduğu bir ortamda PDF’leri yeniden üretmek için aşağıdaki komutları kullanın. Tablolar ve grafikler raporun hazırlandığı tarihteki sonuçları gösterir.

```bash
python -c 'import typst; typst.compile("docs/rapor.typ", output="docs/rapor.pdf", pdf_tags=False)'
python -c 'import typst; typst.compile("docs/sunum.typ", output="docs/sunum.pdf", pdf_tags=False)'
```

[IEEE şablonu lisansı](ieee/LICENSE)
