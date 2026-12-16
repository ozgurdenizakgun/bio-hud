# BIO-HUD Kullanım Kılavuzu

BIO-HUD, kameranla nabzını, gözlerini ve duruşunu takip eder. Nabzın yükseldiğinde, gözlerin
yorulduğunda veya duruşun bozulduğunda kısa bir öneri gösterir.

> Tıbbi cihaz değildir. Değerler tahminidir; sağlık kararları için hekimine danış.

## Açmak

1. `BIO-HUD.command` dosyasına çift tıkla. İlk seferde gerekli paketleri kurar, bu
   birkaç dakika sürebilir.
2. Mac kamera izni isterse **İzin Ver**'i seç.
3. Açılan rehberdeki maddelerin yeşile dönmesini bekle. Bu sırada sakin otur:
   uygulama senin sakin nabzını öğrenir ve sonraki ölçümleri onunla karşılaştırır.

macOS "geliştirici doğrulanamadı" derse: Sistem Ayarları > Gizlilik ve Güvenlik
bölümünün altındaki **Yine de Aç**'a bas.

## Sağ üstteki kutu

| Ne yazıyor | Ne demek | Ne yapmalı |
| --- | --- | --- |
| 🟢 OLAĞAN | Nabzın sakin haline yakın | Devam et |
| 🟡 YÜKSELDİ | Nabzın sakin halinin üstünde | Yavaşla, nefesini uzat |
| 🔴 ÇOK YÜKSELDİ | Belirgin yükselme | Ara ver veya nefes molası başlat |
| 🔵 NORMALİN ÖĞRENİLİYOR | 15 saniyelik temiz sinyal toplanıyor; bir kez yapılır ve hatırlanır | Sakin otur, konuşma |
| 🔵 TAKİPTEYİM | Gözlerin ve duruşun izleniyor; nabız sinyali şu an zayıf | Bir şey yapman gerekmez. Önden ışık nabzı hızlandırır |
| ⚪ YÜZÜN GÖRÜNMÜYOR | Kamera seni bulamadı | Kameranın karşısına geç |

**Nabız değişimi stres ölçümü değildir.** Hareket, kahve, uykusuzluk ve ışık da onu
yükseltir.

- **sinyal zayıf:** Ekrandaki nabız son güvenilir ölçümdür. Biraz sabit dur.
- **az kırpıyorsun:** Ekrana dalınca gözler kurur. 10 kez yavaşça kırp.
- **yana dönüksün:** Duruş ve göz ölçümü, ekrana dönene kadar bekler.

Kutu tıklamalarını engellemez.

## Menü çubuğundaki nabız simgesi

| Seçenek | Ne yapar |
| --- | --- |
| Özet ve ayarlar | Her ölçümü, neden güvenilir olup olmadığıyla gösterir; öneriler ve ayarlar da burada |
| Nefes molası (2 dk) | Ekrandaki daireyle nefes aldırır, nabzını önce/sonra karşılaştırır |
| Kamerayı duraklat | Kamerayı gerçekten kapatır, ışığı söner |
| Uyarıları 1 saat sustur | Öneri ve uyarı göstermez, ölçüm sürer |
| Nabzım çok yükselince sesi kıs | Başta kapalıdır. Açarsan ses %20'ye iner, en geç 5 dakikada geri gelir |
| Sesi şimdi geri aç | Yalnızca ses kısıkken görünür |
| Göstergeyi gizle | Sağ üstteki kutuyu gizler, ölçüm sürer |
| Sakin nabzımı yeniden ölç | Kısa bir süre sakin otur; yeni karşılaştırma noktan o olur |
| Duruşumu yeniden ayarla | 30 saniye dik otur; yeni doğru duruşun o olur |
| Nasıl kullanılır? | Rehberi yeniden açar |
| Çık | Uygulamayı kapatır |

## Akıllı özellikler

Hepsi kapalı başlar. **Özet ve ayarlar > Ayarlar** bölümünden tek tek açabilirsin.

| Özellik | Ne yapar |
| --- | --- |
| Ekran ışığını nabızdan çıkar | Video izlerken ekranın yüzüne vuran ışığı ölçümden siler. macOS "Ekran Kaydı" izni ister; izin verince uygulamayı kapatıp aç |
| Yazım ritmini izle | 20 dakika aynı uygulamada akıcı çalışınca gösterge küçücük bir noktaya iner ve uyarılar susar. Yalnızca nabzın çok yükselirse veya yorgunluk belirtisi çıkarsa geri gelir |
| Önemli uyarıları sesli söyle | Tek cümlelik, düşük tonlu bir ses. Aynı konuda 10 dakikada en çok bir kez konuşur |
| Akıştayken kahverengi gürültü | Çok kısık bir odak sesi. Menüden **Odak sesini çal** ile elle de açılır |
| Her gün bir yüz fotoğrafı | Günün ilk kullanımında sorar. **Karşılaştır** sekmesinde iki günü kaydırarak görürsün |

**Yorgunluk uyarısı** önce senin yazım normalini öğrenir; bunun için yaklaşık yarım saatlik yazı
gerekir. Sonra silme oranın belirgin artar ve aynı anda HRV'n düşerse (HRV ölçülemiyorsa nabzın
yükselirse) ara vermeni söyler. Bu bir tahmindir, tükenmişlik teşhisi değildir.

Akıştan elle çıkmak için menüden **Akış modundan çık**'ı seç.

## İyi ölçüm için

- Yüzüne önden, sabit bir ışık gelsin. Arkandan gelen ışık ölçümü bozar.
- Ekranı göz hizasına getir.
- Nabız ilk kez aranırken 15-20 saniye konuşma ve kıpırdama. Loş ışıkta yarım dakikayı bulabilir.
- Kameraya yaklaş. Yüzün ne kadar büyük görünürse nabız o kadar kolay bulunur.
- Sakin nabzını kahve, spor veya merdivenden hemen sonra ölçme.
- Koyu tende sinyal daha zayıftır; uygulama yanlış sayı göstermek yerine boş bırakabilir.
  Önden güçlü bir ışık yardımcı olur.

**Cilt ve saç ölçümü deneyseldir ve kapalıdır.** Ayarlar'dan açabilirsin. Ürün veya tedavi
önermez; yalnızca değişimi gösterir ve tekrar ölçmeni söyler.

## Gizlilik

- Görüntün hiçbir yere gönderilmez. Günlük yüz kaydını sen açmadıkça saklanmaz da.
- Yazım ritmi yalnızca tuş sayısını, aralarındaki süreyi ve silme tuşunu kullanır. Ne yazdığını
  göremez.
- Ekran ışığı özelliği ekranını göremez; yalnızca 16x16 noktalık bulanık rengini alır, saklamaz.
- Ölçümler yalnızca bu bilgisayarda, ev klasöründeki `.bio_hud` içinde durur.
- **Ayarlar** sekmesinden geçmişini dışa aktarabilir, saklama süresini seçebilir veya
  hepsini silebilirsin.
- Yapay zekâ anahtarı eklemek tek başına hiçbir şey göndermez. Kamera açılmadan önce adres
  gösterilir ve her bilgi türü ayrı ayrı sorulur: nabız, uyarılar, uygulama adı, pencere
  başlığı, günlük ortalamalar. Cilt ve saç ölçümleri hiç gönderilmez.

## Sorun olursa

| Sorun | Çözüm |
| --- | --- |
| "Kamera açılamadı" | Sistem Ayarları > Gizlilik ve Güvenlik > Kamera'da Terminal'e izin ver, Terminal'i kapatıp yeniden aç |
| Sürekli ÖLÇÜLÜYOR | Önden ışık ekle, kameraya yaklaş, sabit dur |
| Duruş uyarısı yanlış | Menüden **Duruşumu yeniden ayarla**'yı seç |
| Ses kısık kaldı | Menüden **Sesi şimdi geri aç**'ı seç |
| Nabız değişimi hep yüksek | Sakinken menüden **Sakin nabzımı yeniden ölç**'ü seç |

## Göstergeyi taşımak

Kutuyu üstteki başlık şeridinden tutup sürükle. Yeri hatırlanır. Şeride çift tıklarsan sağ üst
köşeye döner. Kutunun geri kalanı tıklamayı alttaki pencereye geçirir.

## Nabız okunamıyorsa

Göz, duruş ve mola uyarıları nabız olmadan da çalışır. Son okunan nabız, kaç dakika önce ölçüldüğüyle
birlikte 15 dakika ekranda kalır. Nabız hiç gelmiyorsa **Özet ve ayarlar** penceresinin altındaki **Sinyal kaydı (1 dk)** düğmesine bas.
Bir dakikalık kayıt yalnızca renk sayılarını içerir, görüntü içermez: `~/.bio_hud/signal.csv`.
