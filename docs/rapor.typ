#import "ieee/lib.typ": ieee
#set text(lang:"tr")
#show: ieee.with(
  title:[Hata Odaklı Ardışık LoRA Eğitimi],
  authors: ((name:"Ali Kaya", department:[BLM5109 Kolektif Öğrenme], organization:[Yıldız Teknik Üniversitesi], location:[İstanbul, Türkiye]),),
  paper-size:"a4",
  abstract:[Önceki LoRA adaptörlerinin yanlış yanıtladığı sorulara daha yüksek eğitim ağırlığı vermek topluluk doğruluğunu artırır mı? Bağımsız ve hata odaklı üçlüleri eşit güncelleme bütçesiyle karşılaştırdık. CommonsenseQA'da Qwen2.5-1.5B'yi önce 6.000 soruyla eğittik. 1.221 soruluk proje testinde bağımsız üçlü %79,20, hata odaklı üçlü %79,03 doğruluk elde etti. İkinci deneyde modeli 8.000 soruyla eğittik. Eğitim bölümünden ayırdığımız 740 soruluk E12 testinde üç tekrarın ortalama doğruluğu bağımsız üçlüde %77,84, hata odaklı üçlüde %77,30 oldu. Aynı 1.221 soruluk testte bağımsız üçlünün doğruluğu Qwen3.5-4B'de %84,28, 9B'de %86,32 oldu. Hata katsayısı 0,5 olan üçlünün bağımsız üçlüye göre farkı sırasıyla −0,08 ve −0,22 yüzde puandı. ARC-Easy'nin dört seçenekli 2.360 test sorusunda Qwen2.5-1.5B temel modelinin doğruluğu %88,64, bağımsız üçlünün %90,56, hata katsayısı 0,5 olan üçlünün %90,59 oldu. Son iki yöntem arasındaki farkın %95 güven aralığı −0,11 ile +0,18 yüzde puandı. Eğitim temel modele göre doğruluğu artırdı. Önceki hatalara ağırlık vermek ise bağımsız eğitime göre tutarlı bir kazanç sağlamadı.],
  index-terms: ([LoRA], [kolektif öğrenme], [örnek ağırlıklandırma], [çoktan seçmeli soru yanıtlama])
)

#set par(leading: 0.405em, spacing: 0.36em)
#show figure: set block(spacing: 9pt)
#show table: set table(stroke: 0.4pt)
= Giriş

Bir toplulukta yeni modelin önceki hataları düzeltmesi, doğru yanıtları ne ölçüde koruduğuyla birlikte önem taşır. Eğitim hatasına yüksek ağırlık vermek bazı örneklerin öğrenilmesini kolaylaştırabilir. Buna karşılık zor soruların bir kısmı belirsizse aynı strateji hatalı veya tartışmalı etiketlerin etkisini büyütebilir.

Her modelde, aynı başlangıçları kullanan üçlüler arasında eğitim kaybına uygulanan soru katsayısını değiştirdik. Ana ölçüt, hata odaklı ve bağımsız üçlülerin doğrulukları arasındaki yüzde puan farkıdır. Eğitimsiz modelden elde edilen toplam artış ile bu fark ayrı değerlendirilir.

= İlgili çalışmalar

LoRA, temel modelin ağırlıklarını sabit tutup düşük dereceli güncellemeler öğrenir \[1\]. XGBLoRA ardışık güncellemeleri temel modele birleştirir \[2\]. EnsembleLoRA, birden çok veri kümesinde görevleri gruplar ve eğitim hatası yüksek gruplara ek uyarlama uygular. Çalışmanın AdaBoost uzantısı hatalı örneklerin ağırlıklarını üstel olarak artırır \[3\].

Boosting fikrinden esinlenen bu çalışmada standart AdaBoost uygulanmaz. Her veri kümesinde geçmiş hata payına bağlı sınırlı, doğrusal bir kural incelenir. Adaptörler ayrı kalır ve her soru için tahminler birleştirilir. Katkı, bu kuralın etkisini eşlenmiş başlangıçlar ve aynı soru sırası ile ölçmek, kazanılan ve kaybedilen soruları birlikte saymaktır.

= CommonsenseQA verisi ve puanlama

CommonsenseQA günlük bilgi gerektiren İngilizce sorulardan oluşur \[4\]. Kullanılan dağıtımda \[5\] eğitim bölümünde 9.741, doğrulama bölümünde 1.221, etiketsiz test bölümünde 1.140 soru vardır. Resmî test sorularının cevap anahtarı açık olmadığı için bu bölümü kullanmadık.

Bu çalışmada bölüm adlarını soruların deneydeki işlevine göre kullanıyoruz. *Eğitim* sorularıyla adaptör ağırlıklarını güncelledik. *Doğrulama* sorularıyla ayarları karşılaştırdık. *Test* sorularında ayarları sabitledikten sonra doğruluğu ölçtük.

*Üç modelin ortak testi.* Bir tekrarı çıkardıktan sonra 9.740 eğitim sorusunu 42 tohumuyla karıştırdık. İlk 6.000 soruyu eğitime, sonraki 1.000 soruyu doğrulamaya ayırdık. CommonsenseQA'nın resmî doğrulama bölümündeki 1.221 sorunun tamamını proje testi olarak kullandık.

*Qwen2.5 için E12 testi.* Kalan 2.740 sorunun 2.000'ini ilk 6.000 eğitim sorusuna ekledik. Doğrulama kümesini koruduk. Son 740 soruyu yalnızca E12 testinde kullandık.

Qwen2.5-1.5B-Instruct \[6\] her soruda aynı İngilizce yönergeyi ve beş şıkkı sohbet şablonunda alır. En uzun girdi 138 tokendır. Tüm girdilerde A–E cevapları aynı önekten sonra sırasıyla 32–36 kimlikli tek tokenla kodlandı. Son geçerli konumun beş çıktısına softmax uygulanır. Bu dağılım şıklarla sınırlıdır. Kalibrasyon varsayılmaz.

= Yöntem

A adaptöründe bütün ağırlıklar birdir. Önceki $t$ adaptörün $i$ sorusunda yaptığı hata sayısı $k_i$ olsun. B ve C için ham katsayı ve eğitim ağırlığı
$ u_i = 1 + lambda k_i / t, quad w_i = u_i / (1/N sum_(j=1)^N u_j) $
biçimindedir. Burada $N$ eğitim kümesinin boyutu ve $t$ sırasıyla 1 ve 2'dir. Örneğin $lambda=2$ için C'de sıfır, bir ve iki hatanın ham katsayıları 1, 2 ve 3 olur. Her turda tüm sorular birer kez görülür. $G$ etkin eğitim grubu, $p_i$ ilgili adaptörün dağılımı ve $y_i$ doğru şık olmak üzere kayıp
$ L_G = -1/(abs(G)) sum_(i in G) w_i log p_i(y_i) $
olarak hesaplanır. Yalnız cevap konumu kayba girer. Çapraz entropi yalnızca sorunun seçenekleri üzerinden hesaplanır. Ağırlıkların grup içinde tekrar normalleştirilmesi tek örnekte etkiyi kaldıracağı için payda gerçek örnek sayısıdır.

Her yeni adaptör donmuş modelden ve yeni AdamW durumundan başlar. Yeni tura yalnızca önceki eğitim tahminlerinin hata bilgisi aktarılır. Son kararı her şık için üç olasılığın aritmetik ortalamasının en büyük değeri belirler.

= Deney düzeni

E0 temel model, E1 tek adaptör A, E2 tek bir adaptörün üç epoch boyunca kesintisiz eğitimidir. E3 bağımsız, E4 hata odaklı üçlüdür. A ortak kullanılır. B ve C'nin eşlenmiş sürümleri aynı başlangıç ve veri sırasına sahiptir. A, B ve C için tohumlar 42, 43 ve 44'tür. E2, E3 ve E4 toplam 18.000 örnek gösterimi kullanır.

Qwen2.5-1.5B için tek RTX 4080 SUPER üzerinde BF16 ile sorgu ve değer izdüşümlerine rank 8, ölçek parametresi 16 ve dropout 0,05 uygulandı. Adaptör başına 1.089.536 parametre eğitildi. Sabit öğrenme oranı $10^(-4)$, ağırlık çürümesi sıfır ve etkin batch boyutu 16'dır.

= Doğrulama ve seçim

A, eğitimde 1.242 soruyu yanlış yanıtladı. İlk denemede ($lambda=2$) B bunlardan 238'ini düzeltirken önceki 470 doğru cevabı bozdu. A ve B'nin birlikte kaçırdığı 1.004 soru C'de 2,065 ağırlık aldı. Örneğin bir konuşmayı dinlemek için oditoryuma giden Jan'ın nerede olabileceği sorusunda iki adaptör de “theater” seçeneğini işaretledi. Veri kümesi “high school” yanıtını bekliyordu. Birden fazla mekânın makul olması, yüksek hata oranının etiket belirsizliğini de yansıtabileceğini gösterir.

Doğrulamada E3 792, E4 ise 789 soruyu doğru yanıtladı. E4, E3'ün 7 hatasını giderdi ve 10 doğrusunu bozdu. Üç adaptörün de yanıldığı soru sayısı 166'dan 155'e düşmesine rağmen ortalama tahminin doğruluğu artmadı.

Kayıp, cevap eşlemesi ve ağırlık kontrolleri tekrarlandıktan sonra yalnızca $lambda$ değeri 1'e indirildi. Ortak başlangıç ve kontrol sonuçları korundu. B için yanlışların doğrulara göre ağırlığı üç kattan iki kata düştü. C'de önceki hata sayılarına göre 4.439, 531 ve 1.030 soru sırasıyla 0,822, 1,234 ve 1,645 ağırlık aldı. E4 doğrulamada 794 doğruya ulaştı. E3'e göre yedi kazanım ve beş kayıp getiren bu ayar testten önce sabitlendi.

= Qwen2.5 ile ilk test sonuçları

#figure(table(columns:(auto,auto,auto,auto,auto),align:(left,right,right,right,right),inset:4pt,
  [*Yöntem*],[*Doğr. %*],[*Doğru*],[*Test %*],[*Makro F1*],
  [E0 Temel],[70,4],[850],[69,62],[0,6937],
  [E1 Tek LoRA],[79,2],[951],[77,89],[0,7787],
  [E2 Üç epoch],[80,2],[959],[78,54],[0,7852],
  [E3 Bağımsız],[79,2],[967],[79,20],[0,7918],
  [E4 Hata odaklı],[79,4],[965],[79,03],[0,7902]),
  caption:[Doğr. % sütunu 1.000 doğrulama sorusundaki doğruluğu gösterir. Diğer ölçümler 1.221 test sorusuna aittir.])

E4, E0'a göre 115 ek doğru cevap verdi. Bu 9,42 yüzde puanlık artışın tamamını yeniden ağırlıklandırmaya bağlamak mümkün değildir. E3 tek adaptör A'yı 16, üç epoch eğitilen E2'yi 8 soru geçti. E4 ile E3 farkı ise $100 times (965-967)/1221 = -0.164$ yüzde puandır. Farklar yuvarlanmamış değerlerden hesaplandı.

İki yöntem 959 soruyu birlikte doğru, 248 soruyu birlikte yanlış yanıtladı. Yalnız E4'ün bildiği 6 ve yalnız E3'ün bildiği 8 soru üzerinden iki taraflı tam McNemar testi $p=0.791$ verdi. Bu sonuç E4'ün üstünlüğünü desteklemiyor. Yöntemlerin eşdeğer olduğunu da kanıtlamıyor.

#figure(table(columns:(auto,auto,auto),align:(left,right,right),inset:4pt,
[*Test*],[*Bağımsız*],[*Hata odaklı*],
[A],[951],[951],[B],[968],[957],[C],[959],[940],
[A+B ortalaması],[963],[961],[A+B+C ortalaması],[967],[965],
[Üç adaptör de yanlış],[214],[205]),
caption:[Proje testinde (1.221 soru) tekil ve birleşik doğru sayıları ile ortak hata sayısı.])

Hata odaklı B, A'nın 48 hatasını giderdi ve 42 doğrusunu bozdu. C, B'ye göre 45 hatayı düzeltti ve 62 doğruyu bozdu. Saç için kullanılmayan yuvarlak fırçanın neye örnek olduğu sorusunda E3 “hair brush” derken E4 doğru seçenek “art supplies” yanıtını verdi. Kitapların nerede okunabileceği sorusunda E3 doğru seçenek “table”ı işaretledi, E4 “shelf”i seçti.

= Doğrulama deneyleri

İlk testten sonraki ayar karşılaştırmalarında aynı 1.000 doğrulama sorusu kullanıldı. Amaç, ortak hataları azaltmanın hangi koşullarda topluluğun kararını değiştirdiğini bulmaktı. Eğitim katsayısını $lambda=0.5$ değerine indiren E6 ile iki alternatif hata tanımı sınandı. E7, doğru şıktan daha yüksek puan alan yalnız bir seçenek varsa hataya 1, diğer yanlışlarda 0,25 katkı verdi. E8, hatanın katkısını 1'den en yüksek şık olasılığı ile doğru şık olasılığının farkını çıkararak hesapladı. Doğru cevapların katkısı her ikisinde de sıfırdı. İlk tohum grubunda E7 ve E8, 790'ar doğruyla E3'ün iki soru gerisinde kaldı. E7'de A+B 794 doğru verirken C'nin katılması dört doğru kaybettirdi.

E10'da 42–44, 52–54 ve 62–64 tohum grupları kullanıldı. Her üçlüde ilk tohum A, ikincisi B, üçüncüsü C içindir. E4'ün ilk gruptaki iki soruluk üstünlüğü diğer iki grupta +1 ve −3 oldu. Böylece üç grubun ortalamasında fark kalmadı.

#figure(table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),inset:3.2pt,
  [*Koşul*],[*E3*],[*E4*],[*E6*],
  [6.000, $r=8$],[79,33 ± 0,23],[79,33 ± 0,06],[79,37 ± 0,12],
  [6.000, $r=16$],[79,57 ± 0,15],[79,17 ± 0,21],[79,57 ± 0,21],
  [8.000, $r=8$],[*80,27 ± 0,38*],[—],[80,00 ± 0,10],
  [8.000, oy],[80,20 ± 0,20],[—],[*80,23 ± 0,15*]),
  caption:[1.000 doğrulama sorusunda doğruluk (%) ± örnek standart sapması. İlk üç satır olasılık ortalaması, son satır rank 8 çoğunluk oyudur. Çizgi denenmeyen koşulu gösterir.])

*Eğitim hatasının kestirimi (E9).* Adaptörün eğitimde gördüğü sorulardaki hatası, yeni sorulardaki zorluğu olduğundan düşük gösterebilir. E9, $lambda=1$ kullandı. Üç katlı çapraz tahminde her sorunun hata bilgisi o soruyu görmeyen yardımcı adaptörlerden üretildi. C'nin geçmişini oluştururken B'nin ağırlıkları da iç bölmelerde hesaplandı. Yardımcı eğitimlerle 1.125 yerine 3.000 güncelleme gerekti. Ortalama süre 539,25 saniyeye çıktı. %79,20 doğruluk, daha ucuz bağımsız kontrolün altında kaldı.

*Birleştirme (E11).* Doğrulama kümesinde beş katlı çapraz doğrulama uygulandı. Her turda 800 soruda toplamı bir olan, negatif olmayan 231 ağırlık üçlüsü arasından en yüksek doğruluğu veren seçildi. Seçim dışında kalan 200 soruda ölçüm yapıldı. E6 %79,40'a ulaştı. Eşit ortalamaya göre üç gruptaki net farklar +2, −3 ve +2 soruydu. On farklı kat bölümünün yalnız birinde ortalama fark pozitifti. Ek ağırlık öğrenmeden kullanılan çoğunluk oyu E6'da %79,57 verdi. Üç ayrı oy çıktığında oy alan şıklar arasından ortalama olasılığı en yüksek olan seçildi.

*Kapasite ve veri (E13 ve E12).* Rank 16'da eğitilen parametre sayısı iki katına çıktı. $alpha=16$ sabit kaldığından LoRA ölçek çarpanı $alpha/r$ ikiden bire indi. E3 ve E6 %79,57'de eşitlendi. E12'de rank 8'e dönüldü ve eğitim için 2.000 ek soru kullanıldı. Her üçlüde 1.500 güncelleme yapıldı. E3 ve E6'nın olasılık ortalamaları sırasıyla 0,93 ve 0,63 puan yükseldi. Veri miktarı ile güncelleme sayısı birlikte arttığı için etkileri ayrı ölçülemedi.

= E12 test protokolü

E12 testindeki 740 sorunun kimliklerini ve dosya özetlerini eğitimden önce sabitledik. Eğitim, doğrulama, ortak test ve E12 testi kümeleri arasında ortak kimlik veya standartlaştırılmış soru metni bulmadık. Eğitim boyutu, hata katsayısı ve değerlendirme soruları değiştiği için iki deneyin doğruluklarını doğrudan karşılaştırmıyoruz.

Önceden kaydedilen ana ölçüt, üç tohum grubundaki E6 ve E3 doğruluk farklarının olasılık ortalaması kuralı altında ortalamasıdır. Çoğunluk oyu ikincil karşılaştırmadır. Model, veri bölümleri ve analiz kodu puanlamadan önce sabitlendi. Her grubun şık tahminleri ayrı hesaplandı. Farkın %95 güven aralığı için her sorunun üç gruptaki eşlenmiş doğruluk farkı ortalandı. Ardından 740 soru yerine koyarak 20.000 kez yeniden örneklendi ve dağılımın %2,5 ve %97,5 yüzdelikleri alındı. Bu aralık, seçilen üç tohum grubu sabitken sorulardan kaynaklanan belirsizliği ölçer.

= Qwen2.5 ile E12 test sonuçları

#figure(table(columns:(1fr,auto,auto,auto,auto),align:(left,right,right,right,right),inset:3.3pt,
[*Yöntem*],[*42–44*],[*52–54*],[*62–64*],[*Ort. % ± ss*],
[E3 ortalama],[575],[574],[579],[*77,84 ± 0,36*],
[E6 ortalama],[571],[570],[575],[77,30 ± 0,36],
[E3 oy],[575],[574],[575],[77,66 ± 0,08],
[E6 oy],[574],[574],[571],[77,43 ± 0,23]),
caption:[E12 testinde aynı 740 soruda üç tekrarın doğru sayıları.])

E6 üç grupta da E3'ten dört soru az bildi. Ana fark −0,54 yüzde puandı (%95 güven aralığı −0,99 ile −0,14). Ortalama makro F1 değerleri E3 için 0,7785 ve E6 için 0,7731 oldu. Çoğunluk oyunda E6'nın farkı −0,23 puandı (−0,72 ile +0,23). Bu ikinci aralık sıfırı içerir. Oylamada doğrulama kümesindeki küçük E6 avantajı yeni sorularda korunmadı.

#figure(table(columns:(1fr,auto,auto,auto,auto,auto),align:(left,right,right,right,right,right),inset:3pt,
[*Grup*],[*İkisi doğru*],[*İkisi yanlış*],[*Kazanç*],[*Kayıp*],[*$p$*],
[42–44],[568],[162],[3],[7],[0,344],
[52–54],[568],[164],[2],[6],[0,289],
[62–64],[574],[160],[1],[5],[0,219]),
caption:[Olasılık ortalamasında E3'ten E6'ya geçiş. Kazanç yalnız E6'nın, kayıp yalnız E3'ün bildiği sorudur.])

Her grupta doğruluğu değişen yalnız 6–10 soru vardır. Grup başına kesin McNemar testlerinin hiçbiri %5 düzeyinde anlamlı değildir. Bu testler birer eğitimin kararlarını karşılaştırır. Bootstrap aralığı ise aynı sorular üzerindeki üç eşlenmiş farkın ortalamasına ilişkindir. Aynı 740 sorunun üç kez puanlanması 2.220 bağımsız gözlem sağlamaz.

*Bir hatanın nasıl oluştuğu.* 52–54 grubunda “Where does confetti float?” sorusunda doğru yanıt C (“air”), en yakın rakip A (“streets”) idi. Ortak ilk adaptör A şıkkını seçti. Bağımsız diğer iki adaptör C'yi öne çıkardı. Hata odaklı son adaptör iki şıkka da %45,11 verdi. Böylece E3'te C lehine 1,84 puan olan fark E6'da A lehine 0,34 puana döndü.

#figure(table(columns:(1fr,auto,auto,auto,auto),align:(left,right,right,right,right),inset:3pt,
[*Şık*],[*Ortak üye*],[*E3 ort.*],[*E6 ort.*],[*Değişim*],
[A — streets],[57,40],[46,71],[*46,57*],[−0,14],
[C — air],[39,45],[*48,55*],[46,23],[−2,32]),
caption:[Konfeti sorusunda en yüksek iki şıkkın olasılığı (%). Değişim yuvarlanmış değerlerin farkıdır.])

Aynı grupta üç üyenin birlikte yanıldığı soru sayısı 139'dan 133'e indi. En az bir üyesi doğru bildiği hâlde topluluğun yanlış seçtiği soru sayısı ise 27'den 37'ye yükseldi. Altı ortak hatanın azalmasına karşılık on ek birleştirme hatası oluştu. Net dört soruluk kayıp bu iki etkinin toplamıdır.

= Qwen3.5 ile doğrulama sonuçları

Qwen3.5-4B \[7\] ve Qwen3.5-9B \[8\] için Qwen2.5'in ilk deneyindeki 6.000 eğitim ve 1.000 doğrulama sorusunu kullandık. Tablo VII–X doğrulama sonuçlarını, Tablo XI ise 1.221 soruluk ortak testin sonuçlarını gösterir.

*Model ve eğitim.* Her modelin metin bileşenini kendi sohbet şablonuyla kullandık. Düşünme modunu kapattık ve her girdide A–E harflerinin tek token olduğunu doğruladık. 4B'de BF16 LoRA, 9B'de dört bit NF4 ve çift niceleme ile QLoRA \[9\] kullandık. 9B'de hesaplamalar BF16 ile yapıldı. Sekiz tam dikkat bloğunun sorgu ve değer izdüşümlerine adaptör ekledik. Doğrusal dikkat bloklarının birleşik izdüşümleri sabit kaldı. Rank 8 ve $alpha=16$ ile 4B'de 917.504, 9B'de 1.114.112 parametre eğitildi.

*Eğitim bütçesi.* E2'de tek adaptör aynı 6.000 soruyu üç tur gördü. E3, E4 ve E6'da her adaptör bir tur eğitildi. Böylece dört yöntemde de 18.000 örnek gösterimi ve 1.125 güncelleme yapıldı. E2 yalnızca 42 tohumu ile eğitildiği için Tablo VII'de ilk gruptaki üçlülerle karşılaştırıldı.

#figure(table(columns:(1fr,auto,auto,auto,auto,auto,auto),align:(left,right,right,right,right,right,right),inset:3pt,
[*Model*],[*E0*],[*E1*],[*E2*],[*E3*],[*E4*],[*E6*],
[4B],[751],[*821*],[812],[818],[814],[814],
[9B],[805],[849],[830],[*850*],[847],[849]),
caption:[Qwen3.5 ilk grubunda doğru sayısı (1.000 doğrulama sorusu). Üçlüler olasılık ortalamasını kullanır.])

Üç turluk E2, tek turluk E1'e göre 4B'de dokuz, 9B'de 19 doğru kaybetti. E2'den bağımsız üçlüye geçiş 4B'de 37 hatayı düzeltti ve 31 doğru yanıtı bozdu. 9B'de karşılık gelen sayılar 49 ve 29 oldu. Böylece E3 aynı güncelleme bütçesinde E2'yi sırasıyla 0,6 ve 2,0 yüzde puan geçti. E3'ün tek turluk E1'e göre farkı ise −0,3 ve +0,1 puandı.

*Tohumlara duyarlılık.* E3, E4 ve E6 her modelde 42–44, 52–54 ve 62–64 gruplarında tekrarlandı. Her grubun A adaptörü üç yöntemde ortaktır. E4 için $lambda=1$, E6 için $lambda=0.5$ kullanıldı. Standart sapma üç grubun doğruluklarından hesaplandı.

#figure(table(columns:(1fr,auto,auto,auto,auto,auto),align:(left,right,right,right,right,right),inset:2.8pt,
[*Model*],[*42*],[*52*],[*62*],[*Olasılık (%)*],[*Oy (%)*],
[4B E3],[818],[822],[820],[*82,00 ± 0,20*],[*82,17 ± 0,35*],
[4B E4],[814],[817],[823],[81,80 ± 0,46],[81,57 ± 0,15],
[4B E6],[814],[820],[818],[81,73 ± 0,31],[81,53 ± 0,21],
[9B E3],[850],[852],[854],[*85,20 ± 0,20*],[85,13 ± 0,51],
[9B E4],[847],[848],[851],[84,87 ± 0,21],[84,73 ± 0,42],
[9B E6],[849],[855],[850],[85,13 ± 0,32],[*85,17 ± 0,45*]),
caption:[Qwen3.5 doğrulama kümesindeki doğruluk. İlk üç sayı olasılık ortalamasıyla her grubun doğru sayısıdır. Son iki sütun ortalama ± örnek standart sapmasını verir.])

Olasılık ortalamasında iki modelde de en yüksek ortalama doğruluğu E3 verdi. 9B'de E6, ikinci grupta 855 doğruyla E3'ü üç soru geçti. İlk ve son grupta ise bir ve dört soru geride kaldı. E6'nın ortalama farkı −0,07 puandı. Çoğunluk oyunda sıralama değişti. Üç grubun toplamında E6 bir ek doğru elde etti (+0,03 puan).

#figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:3pt,
[*Fark*],[*Olasılık ortalaması*],[*Çoğunluk oyu*],
[4B E4 − E3],[−0,20 (−0,77 … +0,33)],[−0,60 (−1,27 … +0,03)],
[4B E6 − E3],[−0,27 (−0,70 … +0,17)],[−0,63 (−1,17 … −0,13)],
[9B E4 − E3],[−0,33 (−0,87 … +0,20)],[−0,40 (−0,93 … +0,13)],
[9B E6 − E3],[−0,07 (−0,53 … +0,43)],[+0,03 (−0,40 … +0,50)]),
caption:[E3'e göre ortalama doğruluk farkı ve parantez içinde eşlenmiş %95 güven aralığı (yüzde puan).])

Her sorunun üç tohumdaki farkları birlikte tutularak 20.000 bootstrap örneklemi oluşturuldu. Olasılık ortalamasındaki dört karşılaştırmada da aralık sıfırı içerdi. 4B'de çoğunluk oyuyla E6'nın farkı −0,63 puandı ve aralık sıfırın altında kaldı. Oy sonuçları ikincil analizdir. Çoklu karşılaştırma düzeltmesi uygulanmadı.

Makro F1 de olasılık ortalamasındaki sıralamayı korudu. E3, E4 ve E6 için üç grubun ortalamaları 4B'de 0,8189, 0,8169 ve 0,8163, 9B'de 0,8518, 0,8485 ve 0,8511 oldu.

= Doğrulamada ortak hatalar ve topluluk kararı

Bir topluluk hatası iki durumda ortaya çıkar. Ya bütün üyeler yanılır ya da en az bir üye doğru seçeneği bulduğu hâlde ortalama olasılık başka bir seçeneği öne çıkarır. Bu ayrım, hata ağırlıklandırmasının neden beklenen kazancı vermediğini açıklamaya yardımcı olur.

#figure(table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),inset:3pt,
[*9B hata türü*],[*E3*],[*E4*],[*E6*],
[Üç üye de yanlış],[120,0],[110,7],[113,0],
[En az bir üye doğru],[28,0],[40,7],[35,7],
[Toplam yanlış],[148,0],[151,3],[148,7]),
caption:[9B'nin 1.000 doğrulama sorusundaki hata sayısı. Üç grubun ortalamaları ayrı ayrı yuvarlandı.])

9B'de E4 ile ortak hata sayısı E3'e göre ortalama 9,3 azaldı. Buna karşılık en az bir üyenin doğru bildiği sorulardaki kayıp 12,7 arttı. E6'da yedi ortak hata azaldı, diğer hatalar 7,7 arttı. Dolayısıyla daha fazla soruda doğru seçeneği bulan bir üye olması, o seçeneğin son kararda üstün gelmesine yetmedi.

*Değişen kararlar.* 9B'de E6'nın en iyi sonucu aldığı 52–54 grubunda bile kazanımlarla kayıplar bir aradaydı. E6, E3'ün yedi hatasını düzeltti ve dört doğrusunu kaybetti. Örneğin açık havada araçları durdurmayan bir polisin nerede bulunabileceği sorusunda E3 “statue” seçerken E6 doğru yanıt “street”i buldu. Sallanan bir mobilyanın ayağı altına sözlük konan soruda ise E3 doğru yanıt “table”ı seçti, E6 “chair” yanıtını verdi.

= Qwen3.5 ile ortak test sonuçları

İki modeli aynı 1.221 soruyla test ettik. Testten önce adaptörleri ve ayarları sabitledik. Eğitimi tekrarlamadık. Her modelde üç tohum grubunun yedişer adaptörünü ve E2'nin tek adaptörünü kullandık. Her grupta A ortaktır. E3, E4 ve E6 için üç adaptörün şık olasılıklarını eşit ağırlıkla ortaladık.

#figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:3pt,
[*Yöntem*],[*4B*],[*9B*],
[E0 Temel],[76,09],[79,69],
[E1 Tek tur],[83,89 ± 0,48],[85,80 ± 0,13],
[E2 Üç tur],[83,62],[84,77],
[E3 Bağımsız],[84,28 ± 0,22],[86,32 ± 0,30],
[E4 Hata odaklı],[84,17 ± 0,13],[85,91 ± 0,41],
[E6 Hata odaklı],[84,19 ± 0,16],[86,10 ± 0,19]),
caption:[CommonsenseQA proje testinde doğruluk (%). E0 tek ölçüm, E2 tek eğitimdir. E1, E3, E4 ve E6 için üç tekrarın ortalaması ve örnek standart sapmasını veriyoruz.])

E3'ün temel modele göre test doğruluğu farkı 4B'de +8,19, 9B'de +6,63 yüzde puandı. Hata ağırlıklandırmasının katkısını ölçmek için E4 ve E6'yı aynı eğitim bütçesine sahip E3 ile karşılaştırdık.

#figure(table(columns:(auto,auto,auto),align:(left,right,right),inset:2pt,
[*Fark*],[*4B*],[*9B*],
[E4 − E3],[−0,11 (−0,44 … +0,22)],[−0,41 (−0,82 … 0,00)],
[E6 − E3],[−0,08 (−0,35 … +0,16)],[−0,22 (−0,63 … +0,19)]),
caption:[Test doğruluğu farkı ve %95 güven aralığı (yüzde puan). Her sorunun üç tekrardaki sonuçlarını birlikte tutarak 20.000 eşlenmiş bootstrap örneklemi oluşturduk.])

Her iki modelde de en yüksek ortalama test doğruluğunu E3 verdi. E6, 4B'de iki grupta E3 ile aynı sayıda soruyu doğru yanıtladı, üçüncü grupta üç doğru geride kaldı. 9B'de E6'nın farkları sırasıyla −7, 0 ve −1 doğruydu. Dört güven aralığı da sıfırı içeriyor. Bu sonuçlar hata odaklı eğitimin üstünlüğünü göstermiyor. Yöntemlerin eşdeğer olduğunu da kanıtlamıyor.

= ARC-Easy ile ikinci veri kümesi

Aynı ağırlıklandırma kuralını fen sorularında sınamak için ARC-Easy'yi seçtik \[10\]. Resmî eğitim, doğrulama ve test bölümlerinde sırasıyla 2.251, 570 ve 2.376 soru vardı. Dört şıkkı olmayan 10, 3 ve 11 soruyu çıkardık. Kimlik veya standartlaştırılmış soru metni tekrarlarında önce testi, ardından doğrulamayı koruduk. Eğitimde 14, testte 5 tekrar eledik. Böylece 2.227 eğitim, 567 doğrulama ve 2.360 test sorusu kaldı. Sonuçlar bu alt kümeye aittir.

Sayısal etiketleri seçenek sırasını koruyarak A–D'ye çevirdik. Eğitim ve puanlamada bu dört harfin olasılıklarını kullandık. Qwen2.5-1.5B için Bölüm V'teki rank 8 ayarlarını koruduk. Her adaptör bir turda 140 güncelleme aldı. Üçlü başına 420 güncelleme yaptık. 42–44, 52–54 ve 62–64 gruplarında A'yı E1, E3, E4 ve E6 arasında paylaştık. Testten önce 21 adaptörü sabitledik. Birincil karşılaştırma E4 − E3 ($lambda=1$), ikincil karşılaştırma E6 − E3 ($lambda=0.5$) idi.

#figure(table(columns:(auto,auto,auto,auto),align:(left,right,right,right),inset:4pt,
[*Yöntem*],[*Doğr. %*],[*Test % ± SS*],[*Makro F1*],
[E0 temel],[86,07],[88,64],[0,8865],
[E1 tek LoRA],[89,77],[90,58 ± 0,09],[0,9057],
[E3 bağımsız],[*90,01*],[90,56 ± 0,28],[0,9056],
[E4 hata odaklı],[89,36],[90,42 ± 0,13],[0,9042],
[E6 hata odaklı],[89,65],[*90,59 ± 0,21*],[0,9059]),
caption:[ARC-Easy doğrulukları ve test makro F1 değerleri. E0 tek ölçümdür. Diğer satırlar üç grubun ortalamasını, SS örnek standart sapmasını gösterir.])

#figure(table(columns:(auto,auto,auto,auto,auto,auto),align:(left,right,right,right,right,right),inset:3pt,
[*Yöntem*],[*A*],[*B*],[*C*],[*A+B*],[*A+B+C*],
[E3],[90,58],[90,42],[90,49],[90,55],[90,56],
[E4],[90,58],[90,03],[90,06],[90,41],[90,42],
[E6],[90,58],[90,40],[90,21],[90,49],[90,59]),
caption:[ARC-Easy testinde tekil ve birleşik ortalama doğruluklar (%). Birleşik tahminlerde şık olasılıklarını ortaladık.])

E4, E3'e göre sırasıyla 7, 3 ve 0 doğru kaybetti. Ortalama fark −0,14 yüzde puandı (%95 güven aralığı −0,31 ile +0,03). E6'nın E3'e göre doğru sayısı farkları −1, +1 ve +2 oldu. Üç tekrar boyunca E6, E3'ün 12 yanlışını düzeltti ve 10 doğrusunu kaybetti. Net iki ek doğru, tekrar başına bir sorudan az kazanca karşılık geldi. Ortalama fark +0,03 yüzde puandı (%95 güven aralığı −0,11 ile +0,18). Her sorunun üç gruptaki sonuçlarını birlikte tutarak 20.000 eşlenmiş bootstrap örneklemi kullandık. Aralıklar bu üç başlangıç grubuna koşulludur.

E6 temel modele göre ortalama 46 ek doğru sağladı (+1,95 yüzde puan, %95 güven aralığı +1,09 ile +2,84). Tek LoRA'ya göre fark yalnızca +0,01 puandı (−0,28 ile +0,31). Bu nedenle toplam kazanımı hata ağırlıklandırmasına bağlayamayız.

= Maliyet ve sınırlılıklar

İlk aşamada E3 eğitimi 165,29 saniye sürdü. E4 için eğitim 164,35 saniye, A ve B'nin yeniden puanlanması 48,49 saniye tuttu. İlk testte soru başına süre E1'de 4,10 ms, E3'te 12,34 ms ve E4'te 12,26 ms oldu. İlk aşamada tepe GPU tahsisi 8,51 GiB altında kaldı.

E12'de üçlü başına ortalama eğitim ve gerekli yeniden puanlama süresi E3 için 210,96, E6 için 273,39 saniyeydi. E6 aynı sayıda güncelleme için %29,6 ek süre gerektirdi. E12 testinde üç adaptörün toplam çıkarım süresi soru başına sırasıyla 12,28 ve 12,46 ms oldu. Qwen2.5 ölçümlerinde grup boyutu 16'dır ve model yükleme süresi dışarıda tutulmuştur.

Qwen3.5'te E3, E4 ve E6 için ortalama eğitim ve gerekli yeniden puanlama süreleri 4B'de sırasıyla 16,9, 20,4 ve 20,6 dakika, 9B'de 25,3, 30,2 ve 30,3 dakikaydı. E2 eğitimi 4B'de 16,9 ve 9B'de 24,3 dakika sürdü. Tepe eğitim belleği 4B'de 9,05 GiB, 9B'de 8,65 GiB oldu. 9B'de E3'ün doğrulamada soru başına çıkarım süresi sekizli gruplarda 75,18 ms idi. Model boyutu ve niceleme birlikte değiştiğinden 4B ile 9B arasındaki farkı yalnızca parametre sayısına bağlayamayız.

ARC-Easy'de E1, E3 ve E6 için ortalama eğitim süreleri sırasıyla 29,2, 84,2 ve 107,5 saniye, soru başına test süreleri 5,4, 16,5 ve 16,1 ms oldu. E6 süresi eğitim sorularını yeniden puanlamayı içerir. E1, E6'ya yakın bir doğruluğa yaklaşık üçte bir çıkarım süresinde ulaştı.

Değerlendirme şık harfine dayanır. Proje testindeki 1.221 sorunun 24'ünde, E12 testindeki 740 sorunun 15'inde bir şık metni birden fazla harfte bulunur. İlk bölümde “healthy” hem A hem E konumundadır. Etiket A olan bu soruda E3 doğru, aynı metni E ile seçen E4 yanlış sayıldı. İkinci bölümde çikolataya direnmenin nasıl olacağı sorusunda “hard” kabul edilirken “difficult” reddedildi. Bu tür örnekler, küçük farkların anlamsal olarak yorumlanmasını sınırlar. Puanlama kuralı sonuçlara göre değiştirilmedi.

Doğrulama kümesinin tekrar kullanılması seçim yanlılığına yol açabilir. CommonsenseQA’daki iki test kümesi farklı sorular içerdiği için aralarındaki doğruluk farkı ek verinin etkisini ölçmez. Bulgular iki çoktan seçmeli veri kümesi ve az sayıda eğitim başlangıcıyla sınırlıdır. Veri kümeleri arasında eğitim boyutu ve şık sayısı da değiştiği için farkın nedenini tek başına soru türüne bağlayamayız. Qwen3.5 testinde kullandığımız soruların Qwen2.5 sonuçlarını önceden biliyorduk. Bu nedenle model karşılaştırması daha önce hiç incelenmemiş bir örneklemde tekrarlanmış sayılmaz. Açık soruların ön eğitimde görülmüş olması dışlanamaz.

= Sonuç

Hata odaklı eğitim üç model ve iki veri kümesinde bağımsız üçlüye karşı tutarlı bir üstünlük göstermedi. Qwen2.5 ile E6, CommonsenseQA'nın E12 testinde E3'ün 0,54 puan gerisinde kaldı. ARC-Easy testinde 0,03 puan öne geçti, ancak güven aralığı sıfırı içerdi. Qwen3.5'in iki boyutunda da bağımsız üçlü en yüksek ortalama test doğruluğuna ulaştı. E6, bağımsız üçlünün 4B'de 0,08, 9B'de 0,22 yüzde puan gerisinde kaldı. Hata ağırlıklandırması ise ek çıkarım süresi gerektirdi. Ortak hata sayısı azalırken topluluğun doğru üyeyi izleyemediği soru sayısı artabildi. Bu nedenle yöntemi değerlendirirken her iki hata türünü birlikte izlemek gerekir.

#let repo = sys.inputs.at("repo", default:"https://github.com/Akaya2019/hata-odakli-lora")
#if repo != "" [*Kod.* #link(repo)[#repo]] else [*Kod.* Deney betikleri ve çalıştırma yönergeleri proje dizininde yer almaktadır.]

#heading(numbering:none)[Kaynakça]
#set text(size:8pt)
#set par(first-line-indent:0pt, hanging-indent:1.5em)
\[1\] E. J. Hu ve ark., “LoRA: Low-Rank Adaptation of Large Language Models,” ICLR, 2022. #link("https://arxiv.org/abs/2106.09685")[arXiv:2106.09685].

\[2\] Y. Zhang ve ark., “Less is More: Extreme Gradient Boost Rank-1 Adaption for Efficient Finetuning of LLMs,” 2024. #link("https://arxiv.org/abs/2410.19694")[arXiv:2410.19694].

\[3\] D. Li, Z. Zhang, L. Wang ve H. R. Zhang, “Efficient Ensemble for Fine-tuning Language Models on Multiple Datasets,” 2025, Ek A.2. #link("https://arxiv.org/abs/2505.21930")[arXiv:2505.21930].

\[4\] A. Talmor ve ark., “CommonsenseQA: A Question Answering Challenge Targeting Commonsense Knowledge,” NAACL-HLT, 2019. #link("https://aclanthology.org/N19-1421/")[N19-1421].

\[5\] TAU, #link("https://huggingface.co/datasets/tau/commonsense_qa")[CommonsenseQA], Hugging Face, sürüm 94630fe.

\[6\] Qwen, #link("https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct")[Qwen2.5-1.5B-Instruct], Hugging Face, sürüm 989aa79.

\[7\] Qwen, #link("https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")[Qwen3.5-4B], Hugging Face, sürüm 851bf6e.

\[8\] Qwen, #link("https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a")[Qwen3.5-9B], Hugging Face, sürüm c202236.

\[9\] T. Dettmers, A. Pagnoni, A. Holtzman ve L. Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs,” NeurIPS, 2023. #link("https://arxiv.org/abs/2305.14314")[arXiv:2305.14314].

\[10\] Allen Institute for AI, #link("https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy")[AI2 Reasoning Challenge, ARC-Easy], Hugging Face, sürüm 210d026.
