# Hata Odaklı Ardışık LoRA Eğitimi

Ali Kaya · Yıldız Teknik Üniversitesi · BLM5109 Kolektif Öğrenme

Bir LoRA adaptörünün yanlış cevapladığı sorulara sonraki adaptörün eğitiminde daha fazla ağırlık verirsek ne olur? Bu projede aynı sorularla eğitilen üç bağımsız adaptörü, önceki hatalara göre sırayla eğitilen üç adaptörle karşılaştırdık.

CommonsenseQA’daki ilk değerlendirmede hata odaklı üçlü 1.221 sorunun 965’ini, bağımsız üçlü 967’sini bildi. ARC-Easy’de hata katsayısını 0,5 aldığımızda sıralama değişti. Üç tekrarın toplamında hata odaklı üçlü iki doğru öne geçti. Bu kadar küçük bir farkla hangi yöntemin daha iyi olduğunu söylemek güç.

[IEEE raporu](docs/rapor.pdf) · [Sunum](docs/sunum.pdf) · [ARC-Easy analizi](docs/arc_easy.md) · [Sonuç tabloları](results/)

## Yöntem

Üç adaptör de aynı temel modelden başlar. Modelin kendi ağırlıkları eğitim boyunca sabit kalır. A bütün sorulara eşit ağırlık verir. B’yi eğitirken A’nın, C’yi eğitirken hem A’nın hem B’nin hangi soruları kaçırdığına bakarız.

Örneğin A bir soruyu yanlış, B doğru cevapladıysa hata oranı 1/2 olur. λ = 1 için C’nin eğitiminde o sorunun ham ağırlığı 1 + 1 × 1/2 = 1,5’tir. İkisi de doğru cevapladıysa ağırlık 1, ikisi de yanıldıysa 2 olur. Eğitimden önce her ağırlığı tüm soruların ortalama ağırlığına böleriz. Her turda her soru bir kez görülür.

Yeni bir soruda üç adaptör her seçeneğe bir olasılık verir. Seçeneklerin her biri için bu üç değerin ortalamasını alır, en yüksek ortalamaya sahip seçeneği işaretleriz.

| Kod | Deney |
| --- | --- |
| E0 | Ek eğitim almamış temel model |
| E1 | Tek LoRA adaptörü, bir tur |
| E2 | Tek LoRA adaptörü, üç tur |
| E3 | Birer tur eğitilen üç bağımsız adaptör |
| E4 | Hata odaklı üçlü, λ = 1 |
| E6 | Hata odaklı üçlü, λ = 0,5 |

## Sonuçlar

Tablodaki değerler doğruluk yüzdesidir. Her satırda aynı soruları yanıtlayan yöntemler karşılaştırılır. Çizgi, ilgili deneyin o bölümde yapılmadığını gösterir.

| Veri ve değerlendirme | Model | Eğitim sorusu | E3 | E4 | E6 |
| --- | --- | ---: | ---: | ---: | ---: |
| [CommonsenseQA, ilk değerlendirme (1.221)](results/commonsenseqa/lambda1/metrics.csv) | Qwen2.5-1.5B | 6.000 | 79,20 | 79,03 | — |
| [CommonsenseQA, ikinci değerlendirme (740)](results/commonsenseqa/e12/metrics.csv) | Qwen2.5-1.5B | 8.000 | 77,84 | — | 77,30 |
| [CommonsenseQA, geliştirme (1.000)](results/commonsenseqa/qwen35/summary.csv) | Qwen3.5-4B | 6.000 | 82,00 | 81,80 | 81,73 |
| [CommonsenseQA, geliştirme (1.000)](results/commonsenseqa/qwen35/summary.csv) | Qwen3.5-9B | 6.000 | 85,20 | 84,87 | 85,13 |
| [ARC-Easy, test (2.360)](results/arc/test/summary.csv) | Qwen2.5-1.5B | 2.227 | 90,56 | 90,42 | 90,59 |

İlk satır tek koşuya, diğer satırlar üç tohum grubunun ortalamasına dayanır (42–44, 52–54, 62–64). CommonsenseQA'nın resmî test etiketleri kapalıdır. İlk değerlendirmede resmî doğrulama bölümü, ikincisinde eğitim kaynağından önceden ayrılan 740 soru kullanıldı. Qwen3.5 için yalnız geliştirme sonuçları raporlandı.

ARC-Easy’de temel model %88,64, tek LoRA %90,58 ve E6 %90,59 doğruluğa ulaştı. E6’nın temel modele göre kazandığı ortalama 46 ek doğrunun ne kadarının hata ağırlıklandırmasından geldiğini anlamak için aynı eğitim bütçesini kullanan E3 ile karşılaştırdık. Fark +0,03 yüzde puandı. [Eşlenmiş %95 güven aralığı](results/arc/test/paired.csv) −0,11 ile +0,18 puan arasında kaldı.

## Kurulum

Deneyler Linux, Python 3.10, PyTorch 2.6.0 ve RTX 4080 SUPER (16 GB) ile yürütüldü. Eğitim için BF16 destekli bir NVIDIA GPU, uyumlu sürücü ve Bash gerekir. İndirme adımları `curl` ve `sha256sum` kullanır. Komutları proje kökünde çalıştırın. Kabuk betikleri `venv310` adını kullanır.

```bash
python3.10 -m venv venv310
source venv310/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/runs/mpl"
python -m unittest -q test_e10 test_e11 test_e13 test_variants test_models test_q35
```

Bu testler model indirmeden çalışır. Yerel deney çıktısı gerektiren bazı kontroller atlanır. Yalnızca sonuçları incelemek için kurulum gerekmez.

### Ortak hazırlık

```bash
python -c 'import torch; print(torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())'
python download.py
python prepare.py
python -m unittest -q test_project
```

`download.py`, [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) ve [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) dosyalarını [sabit sürümlerden](config.json) indirir ve [SHA-256 özetlerini](checksums.txt) doğrular. Model ve veri dosyaları kendi kaynaklarındaki kullanım koşullarına tabidir.

## CommonsenseQA

Ana deneyde 6.000 eğitim ve 1.000 geliştirme sorusu kullanılır. İlk iki komut küçük bir teknik kontroldür. Son üç komut geliştirme aşamasından sonra ayarları sabitler ve ayrı değerlendirme bölümünü puanlar.

```bash
bash run.sh kontrol all --smoke
python audit.py kontrol
bash run.sh lambda1 all
python audit.py lambda1
python report.py lambda1 dev
python freeze.py lambda1
bash run.sh lambda1 final
python report.py lambda1 final
```

E6 ve ek tohum gruplarını üretmek, ardından 8.000 eğitim sorusuyla ikinci değerlendirmeyi çalıştırmak için ana deneyden sonra aşağıdaki sırayı izleyin.

```bash
python variants_dev.py E6
python compare_dev.py --through E6
python e10_train.py
python e10_report.py
python e12_train.py
python -m unittest -q test_e12
python e12_report.py
python e12_final.py freeze
python e12_final.py score
```

Ek geliştirme deneylerinde [alternatif hata tanımları](variants_dev.py), [çapraz tahmin](e9_train.py), [öğrenilen birleştirme ağırlıkları](e11.py) ve [rank 16](e13_train.py) incelendi. Ayrıntılar [raporun VIII. bölümünde](docs/rapor.pdf) yer alıyor.

E9 için E10 tamamlandıktan sonra `bash e9.sh` çalıştırın. Bu adım `runs/E9/folds.jsonl` dosyasını oluşturur. Ardından `python -m unittest -q test_e9` ile katları kontrol edebilirsiniz.

## Qwen3.5

Ortak hazırlıktan sonra [4B ve 9B ağırlıklarını](q35.json) indirin. 4B, BF16 LoRA kullanır. 9B, 4 bit NF4 QLoRA kullanır. Model boyutu ve sayısal hassasiyet birlikte değişir.

```bash
python models_fetch.py --q35
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python q35_train.py q35
python q35_train.py q359
python q35_report.py
bash q35_repeat.sh
python q35_summary.py
python q35_repeat_plot.py
```

## ARC-Easy

Ortak hazırlıktaki Qwen2.5 ağırlıkları yeterlidir. [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) verisinde yalnızca dört seçenekli sorular kullanılır. Tekrarları eledikten sonra 2.227 eğitim, 567 geliştirme ve 2.360 test sorusu kalır.

```bash
mkdir -p raw/arc
rev=210d026faf9955653af8916fad021475a3f00453
for split in train validation test; do
  curl -fsSL --retry 2 "https://huggingface.co/datasets/allenai/ai2_arc/resolve/$rev/ARC-Easy/$split-00000-of-00001.parquet" -o "raw/arc/$split.parquet"
done
sha256sum -c arc.sha256
./venv310/bin/python arc_prepare.py
OMP_NUM_THREADS=5 ./venv310/bin/python arc_check.py
bash arc.sh
./venv310/bin/python arc_report.py
```

`arc_check.py` CPU üzerinde 16 eğitim sorusuyla teknik kontrol yapar. `arc.sh` üç tohum grubunda toplam 21 adaptör eğitir. Test puanlaması tüm adaptörler sabitlendikten sonra başlar.

## Çıktılar ve belgeler

- [results/](results/) raporda kullanılan toplu CSV tablolarının sabit kopyalarını içerir. Yeni çalıştırmalar sonuçlarını `runs/` altına yazar. Soru düzeyindeki tahminler, ağırlıklar, ham veri ve sanal ortam Git dışında tutulur.
- Kesilen bir eğitimi aynı ayarlar ve aynı koşu adıyla yeniden başlatabilirsiniz. Yeni bir ayar denemek için ayrı bir çalışma dizini kullanın. Daha önce değerlendirilmiş test sorularını yeni ayar seçimine dahil etmeyin.
- [Rapor](docs/rapor.typ) ve [sunum](docs/sunum.typ) düzenlenebilir Typst kaynaklarıdır. Grafik ve tablolar sabittir. [IEEE şablonunun lisansı](docs/ieee/LICENSE) şablon dizinindedir.

PDF dosyalarını Liberation yazı tipleri kurulu bir ortamda yeniden oluşturmak için proje kökünde çalıştırın.

```bash
python -c 'import typst; typst.compile("docs/rapor.typ", output="docs/rapor.pdf", pdf_tags=False)'
python -c 'import typst; typst.compile("docs/sunum.typ", output="docs/sunum.pdf", pdf_tags=False)'
```
