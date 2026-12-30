#set document(title:"Hata Odaklı Ardışık LoRA Eğitimi",author:"Ali Kaya")
#set page(width:960pt,height:540pt,margin:(x:61pt,y:49pt))
#let ink=rgb("#122e49")
#let green=rgb("#006f68")
#set text(font:"Liberation Sans",lang:"tr",size:22pt,fill:ink)
#set par(leading:0.55em)
#let title(t) = block(below:29pt)[#text(size:33pt,weight:"bold",t)]
#let cue(t) = text(weight:"bold",fill:green,t)
#let source(t) = place(bottom+left)[#text(size:11pt,fill:ink,t)]
#let tab(cols, ..items) = {
  set text(size:20pt)
  table(columns:cols,align:(left,right,right,right,right),inset:(x:10pt,y:10pt),
    stroke:(x:none,y:0.5pt+rgb("#b5caca")),..items)
}
#align(horizon)[
#text(size:19pt,fill:green,weight:"bold")[Yıldız Teknik Üniversitesi]
#v(17pt)
#text(size:49pt,weight:"bold")[Hata Odaklı Ardışık\ LoRA Eğitimi]
#v(29pt)
Ali Kaya \
BLM5109 Kolektif Öğrenme
]
#pagebreak()
#set page(footer:context align(right,text(size:12pt,fill:green)[#counter(page).display()]))
#set text(size:24pt)
#let take(t) = block(above:24pt)[#text(size:26pt,weight:"bold",fill:green,t)]
#let label(t) = block(below:8pt)[#text(size:18pt,fill:green,weight:"bold",t)]
#let results(cols,..cells) = {
  set text(size:23pt)
  table(columns:cols,align:(left,right,right,right),inset:(x:12pt,y:13pt),
    stroke:(x:none,y:0.6pt+rgb("#b5caca")),..cells)
}
#title[Konfeti nerede süzülür?]
#grid(columns:(.88fr,1.3fr),gutter:40pt,[
  A. Sokaklarda #v(8pt)
  B. Büyük şehirlerde #v(8pt)
  C. Havada #v(8pt)
  D. Suda #v(8pt)
  E. Kâğıt öğütücüde
],[
  #label[Modelin ilk yanıtı]
  #text(size:32pt,weight:"bold")[A. Sokaklarda]
  #v(23pt)
  #label[Cevap anahtarı]
  #text(size:32pt,weight:"bold")[C. Havada]
])
#take[Bir modelin yaptığı hatalar, sonraki modelin daha iyi öğrenmesini sağlar mı?]
#source[CommonsenseQA, “Where does confetti float?” sorusunun Türkçe çevirisi. Qwen2.5, 740 soruluk E12 testi, 52–54 grubu.]

#let rust=rgb("#af461e")
#let pale=rgb("#dcefea")
#let guide=rgb("#cedbdd")
#let at(x,y,w,t)=place(top+left,dx:x*1pt,dy:y*1pt,block(width:w*1pt,t))
#let word(x,y,w,t,c:ink,n:20,strong:false)=at(x,y,w,text(size:n*1pt,fill:c,weight:if strong {"bold"} else {"regular"},t))
#let bar(x,y,w,h,c)=place(top+left,dx:x*1pt,dy:y*1pt,rect(width:w*1pt,height:h*1pt,fill:c))
#let dot(x,y,c)=place(top+left,dx:(x - 7)*1pt,dy:(y - 7)*1pt,circle(radius:7pt,fill:c))
#pagebreak()
#title[Üç adaptör nasıl tek bir yanıt verir?]
#cue[LoRA], büyük modelin ağırlıklarını sabit tutar. Eğitim sırasında yalnızca modele eklediğimiz küçük bir parçayı, yani adaptörü, güncelleriz.
#v(22pt)
#grid(columns:(1fr,1fr),gutter:48pt,[
  #label[Üç ayrı eğitim]
  Aynı temel modelle üç adaptör eğitiriz. Başlangıç değerleri ve soruların sırası değişince yanıtlar da değişebilir.
],[
  #label[Tek ortak karar]
  Her adaptör her şık için birer olasılık verir. Her şıkkın ortalamasını alır, en yüksek ortalamaya sahip şıkkı seçeriz.
])
#source[Hu ve ark. (2022), LoRA. Proje raporu, Bölüm IV.]
#pagebreak()
#title[Hata odaklı LoRA eğitimi nasıl ilerliyor?]
Her adaptör aynı temel modelden başlar. Oklar, hangi adaptörlerin hatalarını sonraki eğitimde kullandığımızı gösterir.
#block(width:100%,height:203pt)[
  #for (i,t) in (
    [Tüm sorulara eşit ağırlık veririz.],
    [A’nın yanlış yaptığı soruların ağırlığını artırırız.],
    [En yüksek ağırlığı hem A’nın hem B’nin yanıldığı sorulara veririz.]
  ).enumerate() {
    let x=i*304
    at(x,22,230,block(width:230pt,height:171pt,fill:pale,inset:14pt)[
      #text(size:23pt,fill:green,weight:"bold")[Adaptör #("A","B","C").at(i)]
      #v(3pt)
      #set par(leading:0.39em)
      #text(size:20pt,t)
    ])
    if i < 2 {
      word(x+230,72,74,align(center,("A","A + B").at(i)),c:green,n:17,strong:true)
      word(x+230,91,74,align(center)[→],c:green,n:46)
    }
  }
]
#cue[Bağımsız eğitimde] üç adaptör de tüm sorulara eşit ağırlık verir. Soru kümesi ve eğitim adımı sayısı iki yöntemde de aynıdır.
#source[Proje raporu, Bölüm IV–V. Her iki yöntemde de son kararı üç adaptörün şık olasılıklarının ortalaması belirler.]
#pagebreak()
#title[Bir sorunun ağırlığı nasıl değişiyor?]
C adaptörünü eğitirken A ve B’nin her eğitim sorusuna verdiği yanıtları kontrol ederiz. Bu örnekte hata katsayısı 1.
#block(width:100%,height:196pt)[
  #for (i,t) in ([İkisi de doğru],[Biri yanlış],[İkisi de yanlış]).enumerate() {
    let y=25+i*56
    let w=225+i*112.5
    word(0,y+5,215,t,n:22)
    bar(211,y,w,28,(rgb("#82bcb2"),rgb("#40968a"),green).at(i))
    word(226+w,y+5,120,("1 kat","1,5 kat","2 kat").at(i),n:22,strong:true)
  }
]
#take[İkisi de yanılırsa sorunun kaybına iki kat ağırlık veririz.]
Soruyu eğitim sırasında yine bir kez gösteririz.
#source[Proje raporu, Denklem 1–2. Tüm ağırlıkları kendi ortalamalarına böldüğümüzde bu oranlar korunur.]
#pagebreak()
#title[Konfeti sorusuna geri dönelim]
Bu soruyu eğitim dışında tuttuk. İlk adaptör iki grupta da aynıydı. En yüksek puanı alan iki şıkkın ortalamaları şöyleydi.
#v(12pt)
#results((1.5fr,1fr,1fr),[*Üçlü*],[*Sokaklarda*],[*Havada*],
[Bağımsız],[%46,71],[#cue[%48,55]],
[Hata odaklı],[*%46,57*],[%46,23])
#take[Bağımsız üçlü doğru yanıtı buldu.]
Hata odaklı üçlüde “sokaklarda” yalnızca 0,34 yüzde puan öne geçti. Bu küçük fark son kararı değiştirdi.
#source[Qwen2.5, 740 soruluk E12 testi, 52–54 grubu. Hata katsayısı 0,5. Diğer üç şıkkı tabloda göstermedik. Proje raporu, Tablo VI.]
#pagebreak()
#title[CommonsenseQA sorularını nasıl ayırdık?]
Eğitim sorularıyla adaptörleri eğittik. Ayarları doğrulama sorularıyla seçtik ve başarıyı test sorularıyla ölçtük.
#v(6pt)
#tab((1fr,1.1fr,1.1fr),
[*Soruların rolü*],[*Üç modelin ortak testi*],[*Qwen2.5 E12 testi*],
[Eğitim],[6.000 soru],[8.000 soru],
[Doğrulama],[1.000 soru],[1.000 soru],
[*Test*],[#cue[1.221 soru]],[#cue[740 soru]],
[Testin kaynağı],[Resmî doğrulama],[Eğitimden ayrılan sorular])
#v(10pt)
#text(size:20pt)[CommonsenseQA’nın resmî testinin cevap anahtarı açık değil. Bu yüzden üç modeli de resmî doğrulama bölümündeki 1.221 soruyla test ettik.]
#source[CommonsenseQA, proje raporu Bölüm III ve IX. İkinci deneyde ilk 6.000 eğitim sorusuna 2.000 soru ekledik.]
#pagebreak()
#title[Bağımsız üçlü kaç soru fazla bildi?]
Qwen2.5-1.5B için ilk satır tek ölçümü, ikinci satır aynı 740 soruda üç tekrarın ortalamasını gösteriyor.
#block(width:100%,height:206pt)[
  #word(0,15,355,[Doğruluk (bağımsız / hata odaklı)],n:17,c:green,strong:true)
  #for (i,t) in (("Ortak test (1.221)","%79,20 / %79,03",2),("E12 testi (740)","%77,84 / %77,30",4)).enumerate() {
    let y=55+i*82
    word(0,y - 6,305,t.at(0),strong:true,n:21)
    word(0,y+22,290,t.at(1),n:19)
    bar(310,y,94*t.at(2),34,green)
    word(325+94*t.at(2),y+7,125,[+#t.at(2) soru],n:23,strong:true,c:green)
  }
]
#take[E12 testinde bağımsız üçlü her tekrarda dört soru fazla bildi.]
#source[Proje raporu, Tablo I ve IV. İlkinde 6.000 eğitim sorusu ve λ = 1, ikincisinde 8.000 soru ve λ = 0,5 kullandık.]
#pagebreak()
#title[Qwen3.5 doğrulama sonuçları]
Her modeli 6.000 soruyla eğittik. Grafik, 1.000 doğrulama sorusundaki doğruluğun üç tekrardaki ortalamasını gösteriyor.
#block(width:100%,height:227pt)[
  #for (i,c) in (green,rust).enumerate() {
    dot(290+i*305,21,c)
    word(306+i*305,13,210,("Qwen3.5-4B","Qwen3.5-9B").at(i),c:c,strong:true)
  }
  #for i in range(6) {
    let x=265+i*110
    bar(x,49,1,139,guide)
    word(x - 24,198,48,align(center)[%#(81+i)],n:16)
  }
  #for (i,t) in (("Bağımsız",82,85.2,"%82,00","%85,20"),("Hata odaklı, katsayı 1",81.8,84.87,"%81,80","%84,87"),("Hata odaklı, katsayı 0,5",81.73,85.13,"%81,73","%85,13")).enumerate() {
    let y=65+i*53
    word(0,y - 8,254,t.at(0),n:20)
    for (j,c) in (green,rust).enumerate() {
      let x=265+(t.at(j+1) - 81)*110
      bar(x+10,y - 12,80,24,white)
      dot(x,y,c)
      word(x+13,y - 9,95,t.at(j+3),c:c,strong:true,n:21)
    }
  }
]
#take[Bağımsız üçlü iki modelde de az farkla öndeydi.]
#source[Proje raporu, Tablo VIII. Şık olasılıklarının ortalamasını kullandık. Bu grafikte yalnızca doğrulama sonuçları yer alıyor.]
#pagebreak()
#title[Ortak hatalar azalınca doğruluk neden artmadı?]
Qwen3.5-9B’nin doğrulama kümesindeki hatalarını iki gruba ayırdık.
#block(width:100%,height:224pt)[
  #bar(0,20,18,18,ink)
  #word(28,20,310,[Üç adaptör de yanıldı.],n:19)
  #bar(302,20,18,18,rust)
  #word(330,20,505,[En az bir adaptör doğru yanıtı buldu.],n:19,c:rust)
  #word(728,62,110,align(center)[Toplam],n:17,strong:true)
  #for (i,t) in (("Bağımsız",120,28,"120","28","148"),("Hata odaklı",332/3,122/3,"110,7","40,7","151,3")).enumerate() {
    let y=91+i*65
    word(0,y+12,170,t.at(0),n:21)
    let x=159
    for (j,c) in (ink,rust).enumerate() {
      let w=t.at(j+1)*3.64
      bar(x,y,w,43,c)
      word(x,y+12,w,align(center,t.at(j+3)),c:white,strong:true,n:21)
      x+=w
    }
    word(728,y+12,110,align(center,t.at(5)),strong:true,n:22)
  }
]
#take[Ortak hatalar yaklaşık 9 azaldı, diğerleri yaklaşık 13 arttı.]
Sonuçta üçlü, 1.000 soruda ortalama 3,3 ek hata yaptı.
#source[Proje raporu, Tablo X. Hata katsayısı 1. Üç tekrarın ortalamalarını ayrı ayrı yuvarladık.]
#pagebreak()
#title[Tek bir deneye baksaydık ne derdik?]
Qwen3.5-9B’de hata katsayısını 0,5’e indirdik. Aynı 1.000 doğrulama sorusunda hata odaklı üçlünün kaç doğru yanıt kazandığını veya kaybettiğini ölçtük.
#block(width:100%,height:201pt)[
  #word(175,12,292,align(center)[Bağımsız üçlü önde],c:ink,strong:true,n:18)
  #word(481,12,323,align(center)[Hata odaklı üçlü önde],c:green,strong:true,n:18)
  #bar(473,41,2,156,ink)
  #for (i,v) in (-1,3,-4).enumerate() {
    let y=52+i*54
    let x=474+v*64
    let c=if v < 0 {ink} else {green}
    word(0,y+4,147,[#(i+1). tekrar],n:21)
    bar(calc.min(x,474),y,calc.abs(v)*64,28,c)
    word(if v < 0 {x - 54} else {x+11},y+4,49,align(center,("−1","+3","−4").at(i)),c:c,n:22,strong:true)
  }
]
#take[Hata odaklı üçlü yalnızca ikinci tekrarda öne geçti.]
#source[Proje raporu, Tablo VIII. Her satırda hata odaklı üçlünün doğru sayısından bağımsız üçlünün doğru sayısını çıkardık. Ayrıntılar Ek 3’te.]
#pagebreak()
#title[Qwen3.5 test sonuçları]
İki modeli de Qwen2.5 ile daha önce kullandığımız 1.221 soruda test ettik. Eğitim ve doğrulama sorularını teste katmadık.
#tab((1.7fr,1fr,1fr),[*Yöntem*],[*4B*],[*9B*],
[E0 Temel model],[%76,09],[%79,69],
[E1 Tek LoRA, bir tur],[%83,89 ± 0,48],[%85,80 ± 0,13],
[E2 Tek LoRA, üç tur],[%83,62],[%84,77],
[E3 Bağımsız üçlü],[%84,28 ± 0,22],[%86,32 ± 0,30],
[E4 Hata odaklı, λ = 1],[%84,17 ± 0,13],[%85,91 ± 0,41],
[E6 Hata odaklı, λ = 0,5],[%84,19 ± 0,16],[%86,10 ± 0,19])
#text(size:20pt,fill:green,weight:"bold")[Bağımsız üçlünün temel modele göre farkı 4B’de +8,19, 9B’de +6,63 yüzde puan.]
#source[Proje raporu, Tablo XI. E0 ve E2 tek ölçümdür. Diğer satırlar üç tekrarın ortalama doğruluğunu ve örnek standart sapmasını gösterir.]
#pagebreak()
#title[ARC-Easy’de eğitim ne kazandırdı?]
Qwen2.5-1.5B’yi 2.227 fen sorusuyla eğittik. Dört seçenekli 2.360 test sorusunda her yöntemin temel modele göre kazancını ölçtük.
#block(width:100%,height:220pt)[
  #word(0,12,315,[Yöntem],n:18,strong:true)
  #word(275,12,155,[Doğruluk],n:18,strong:true)
  #word(424,12,410,[Ortalama ek doğru sayısı],n:18,strong:true)
  #for (i,t) in (("Temel model","%88,64",0,"0"),("Tek LoRA","%90,58",137/3,"+45,7"),("Bağımsız üçlü","%90,56",136/3,"+45,3"),("Hata odaklı, katsayı 1","%90,42",42,"+42"),("Hata odaklı, katsayı 0,5","%90,59",46,"+46")).enumerate() {
    let y=48+i*36
    let w=t.at(2)*6.8
    let c=if i==4 {green} else {ink}
    word(0,y,270,t.at(0),n:20,c:c)
    word(275,y,135,t.at(1),n:20,c:c,strong:true)
    if i>0 { bar(424,y,w,18,c) }
    word(436+w,y,89,t.at(3),n:20,c:c,strong:true)
  }
]
#take[Tek LoRA da hata odaklı üçlüye çok yakın bir sonuç aldı.]
#source[Proje raporu, Tablo XIII. Temel modeli bir kez ölçtük. Diğer sonuçlar üç tekrarın ortalamasıdır. Doğrulama için 567 ayrı soru kullandık.]
#pagebreak()
#let legend-ci() = {
  dot(9,67,green)
  word(27,59,810,[*Nokta* üç tekrarın ortalama doğruluk farkını gösterir (yüzde puan).],n:18)
  bar(0,94,19,3,green)
  word(27,87,810,[*Yatay çizgi* %95 güven aralığıdır. Çizgi uzadıkça tahmindeki belirsizlik artar.],n:18)
  bar(8,113,2.5,20,ink)
  word(27,115,810,[*Koyu dikey çizgi* sıfır farkı gösterir. Solda bağımsız üçlü, sağda hata odaklı üçlü öndedir.],n:18)
}
#let interval(x,y,scale,t) = {
  let a=x+scale*t.at(0)
  let b=x+scale*t.at(2)
  bar(a,y - 1.5,b - a,3,green)
  bar(a - 1,y - 5,2,10,green)
  bar(b - 1,y - 5,2,10,green)
  dot(x+scale*t.at(1),y,green)
}
#title[Testte hangi üçlü önde?]
#legend-ci()
#word(0,159,228,[Veri kümesi ve model],n:17,strong:true)
#word(224,159,66,align(right)[E6 − E3],n:17,strong:true)
#word(316,159,280,[Bağımsız üçlü önde],n:17,strong:true)
#word(600,159,238,align(right)[Hata odaklı üçlü önde],n:17,strong:true)
#for (i,t) in ("−1,0","−0,8","−0,6","−0,4","−0,2","0","+0,2","+0,4").enumerate() {
  let x=320+71*i
  bar(x - 0.5,184,if i==5 {2.5} else {1},143,if i==5 {ink} else {guide})
  word(x - 20,336,40,align(center,t),n:16,strong:i==5)
}
#for (i,t) in (("CommonsenseQA 1,5B","−0,54",(-0.991,-0.541,-0.135)),("CommonsenseQA 4B","−0,08",(-0.355,-0.082,0.164)),("CommonsenseQA 9B","−0,22",(-0.628,-0.218,0.191)),("ARC-Easy 1,5B","+0,03",(-0.11,0.028,0.18))).enumerate() {
  let y=201+36*i
  word(0,y - 8,220,t.at(0),n:18)
  word(221,y - 8,69,align(right,t.at(1)),n:18,c:green,strong:true)
  interval(675,y,355,t.at(2))
}
#word(0,364,838,[Yalnızca CommonsenseQA 1,5B’de bağımsız üçlü açıkça önde. ARC-Easy’de nokta sağda ama aralık sıfırı içerdiği için üstünlük belirsiz.],n:20,c:green,strong:true)
#source[Proje raporu, Bölüm X, XIII ve XIV. E6 (hata katsayısı 0,5) ile E3’ü (bağımsız üçlü) karşılaştırdık. CommonsenseQA’da 1,5B için 740, 4B ve 9B için 1.221, ARC-Easy’de 2.360 soru kullandık.]
#pagebreak()
#title[Önceki hatalara ağırlık vermek işe yaradı mı?]
#text(size:30pt,weight:"bold",fill:green)[Eğitimden sonra doğruluk arttı. Hatalara ağırlık vermek bağımsız üçlüye karşı tutarlı bir üstünlük sağlamadı.]
#v(17pt)
#label[Ortak hataların azalması neden yetmedi?]
9B’de bir adaptör doğru şıkkı bulsa bile diğer ikisinin puanları yanlış şıkkı öne çıkarabildi.
#v(14pt)
#label[ARC-Easy’de hangi yöntemi seçerdik?]
Tek LoRA %90,58, hata odaklı üçlü %90,59 doğruluk elde etti. Tek LoRA bir soruyu yaklaşık üçte bir sürede yanıtladı.
#source[Proje raporu, Bölüm XII–XVI. CommonsenseQA’da üç modeli, ARC-Easy’de Qwen2.5-1.5B’yi değerlendirdik.]
#pagebreak()
#set text(size:22pt)
#title[Ek 1. LoRA ve QLoRA ayarları]
Her iki modelde de aynı 6.000 eğitim ve 1.000 doğrulama sorusunu kullandık. Düşünme modunu kapattık ve yanıtları tek harf üzerinden puanladık.
#v(14pt)
#tab((2.1fr,1.5fr,1.5fr),[*Eğitim ayarı*],[*Qwen3.5-4B*],[*Qwen3.5-9B*],
[Yöntem],[BF16 LoRA],[4 bit NF4 QLoRA],
[Adaptör parametreleri],[917.504],[1.114.112],
[Tepe GPU belleği],[9,05 GiB],[8,65 GiB])
#v(15pt)
Her modelde sekiz tam dikkat bloğunda LoRA derecesini 8, alfa değerini 16 tuttuk. Boyut ve sayısal hassasiyet birlikte değiştiği için boyutun etkisini tek başına ölçemiyoruz.
#source[Proje raporu, Bölüm XI ve XV. Qwen3.5-4B ve 9B model kartları. Dettmers ve ark. (2023), QLoRA.]

#pagebreak()
#set text(size:22pt)
#title[Ek 2. Aynı eğitim bütçesiyle karşılaştırma]
E2’de tek adaptörü üç tur, E3, E4 ve E6’da üç adaptörü birer tur eğittik. Dört yöntemde de 1.125 güncelleme yaptık.
#v(13pt)
#tab((2.7fr,1fr,1fr),[*Doğrulamada doğru yanıt*],[*4B*],[*9B*],
[E0  Temel model],[751],[805],
[E1  Tek adaptör, bir tur],[*821*],[849],
[E2  Tek adaptör, üç tur],[812],[830],
[E3  Bağımsız üçlü],[818],[*850*],
[E4  Hata odaklı, λ = 1],[814],[847],
[E6  Hata odaklı, λ = 0,5],[814],[849])
#source[Proje raporu, Tablo VII. 1.000 doğrulama sorusu. E2 tek koşudur (tohum 42). Üçlüler 42–44 grubunun olasılık ortalamasını kullanır.]

#pagebreak()
#set text(size:22pt)
#title[Ek 3. Qwen3.5 doğrulama sonuçları]
E3 bağımsız üçlüdür. E4’te hata katsayısı 1, E6’da 0,5’tir. Son sütun ortalama doğruluğu ve örnek standart sapmasını gösterir.
#v(13pt)
#tab((1.65fr,1fr,1fr,1fr,1.85fr),[*Model ve yöntem*],[*42–44*],[*52–54*],[*62–64*],[*Ortalama ± SS*],
[*4B  E3*],[818],[822],[820],[#cue[%82,00 ± 0,20]],
[4B  E4],[814],[817],[823],[%81,80 ± 0,46],
[4B  E6],[814],[820],[818],[%81,73 ± 0,31],
[*9B  E3*],[850],[852],[854],[#cue[%85,20 ± 0,20]],
[9B  E4],[847],[848],[851],[%84,87 ± 0,21],
[9B  E6],[849],[855],[850],[%85,13 ± 0,32])
#source[Proje raporu, Tablo VIII. Ortadaki üç sütunda aynı 1.000 doğrulama sorusundaki doğru sayıları yer alıyor. Standart sapma yüzde puan cinsindendir.]

#pagebreak()
#set text(size:22pt)
#title[Ek 4. Doğrulamada karar kuralının etkisi]
#legend-ci()
#word(0,155,178,[Qwen3.5],n:18,strong:true)
#for (j,h) in ("Olasılık ortalaması","Çoğunluk oyu").enumerate() {
  let left=148+353*j
  let zero=left+242
  word(left,155,337,align(center,h),n:18,strong:true)
  for (k,v) in ("−1,0","−0,5","0","+0,5").enumerate(){
    let x=zero+66*(k - 2)
    bar(x - 0.5,182,if k==2 {2.5} else {1},143,if k==2 {ink} else {guide})
    word(x - 24,334,48,align(center,v),n:16,strong:k==2)
  }
  for (i,t) in (
    ("4B", "E4 − E3",(-0.77,-0.20,0.33,"−0,20"),(-1.27,-0.60,0.03,"−0,60")),
    ("4B", "E6 − E3",(-0.70,-0.27,0.17,"−0,27"),(-1.17,-0.63,-0.13,"−0,63")),
    ("9B", "E4 − E3",(-0.87,-0.33,0.20,"−0,33"),(-0.93,-0.40,0.13,"−0,40")),
    ("9B", "E6 − E3",(-0.53,-0.07,0.43,"−0,07"),(-0.40,0.03,0.50,"+0,03"))
  ).enumerate() {
    let y=199+36*i
    if j==0 {
      word(0,y - 8,36,t.at(0),n:18,strong:true)
      word(43,y - 8,92,t.at(1),n:18)
    }
    let data=t.at(2+j)
    word(left,y - 8,54,align(right,data.at(3)),n:18,c:green,strong:true)
    interval(zero,y,132,data)
  }
}
#word(0,368,838,[Olasılık ortalamasında dört aralık da sıfırı içeriyor. Çoğunluk oyunda yalnızca 4B’de E6’nın aralığı tamamen solda. Bu karşılaştırmada E3 önde.],n:19.5,c:green,strong:true)
#source[Proje raporu, Tablo IX. E3 bağımsız üçlüdür. Hata katsayısı E4’te 1, E6’da 0,5’tir. Çoğunluk oyu ikincil analizdir. Çoklu karşılaştırma düzeltmesi uygulamadık.]
#pagebreak()
#set text(size:22pt)
#title[Ek 5. Eğitim ne kadar sürdü?]
E4 ve E6’da ilk iki adaptörle eğitim sorularını yeniden puanladık. Bu ek işlem, güncelleme sayısı aynı kalsa da toplam süreyi uzattı.
#v(16pt)
#tab((2.3fr,1fr,1fr,1fr),[*Ortalama süre (dakika)*],[*E3*],[*E4*],[*E6*],
[Qwen3.5-4B],[16,9],[20,4],[20,6],
[Qwen3.5-9B],[25,3],[30,2],[30,3])
#v(23pt)
#cue[9B’de E6 yaklaşık beş dakika daha uzun sürdü.]
#parbreak()
Bu ek süre karşılığında üç grubun ortalamasında bağımsız eğitime göre tutarlı bir doğruluk artışı görmedik.
#source[Proje raporu, Bölüm XV. RTX 4080 SUPER üzerinde eğitim ve gerekli yeniden puanlama süreleri. Model yükleme ve doğrulama çıkarımı hariç.]
#pagebreak()
#set text(size:22pt)
#title[Ek 6. ARC-Easy testinde üç tekrar]
Ortadaki üç sütun aynı 2.360 test sorusunda alınan doğru sayısını gösteriyor. Temel model tek ölçümde 2.092 soruyu doğru yanıtladı.
#v(11pt)
#tab((2.35fr,1fr,1fr,1fr,1.7fr),[*Yöntem*],[*42–44*],[*52–54*],[*62–64*],[*Ortalama ± SS*],
[E1  Tek LoRA],[2.140],[2.137],[2.136],[%90,58 ± 0,09],
[E3  Bağımsız],[2.144],[2.137],[2.131],[%90,56 ± 0,28],
[E4  Hata odaklı, λ = 1],[2.137],[2.134],[2.131],[%90,42 ± 0,13],
[E6  Hata odaklı, λ = 0,5],[2.143],[2.138],[2.133],[%90,59 ± 0,21])
#v(12pt)
#cue[E6’nın E3’e göre farkı sırasıyla −1, +1 ve +2 soruydu.]
#parbreak()
E4’ün E3’e göre farkı ise −7, −3 ve 0 soruydu.
#source[Proje raporu, Bölüm XIV. Üç tohum grubunda ortalama doğruluk ve örnek standart sapması. SS yüzde puan cinsindendir.]
