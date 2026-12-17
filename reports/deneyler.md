# Deney günlüğü

## 17 Aralık 2026 · Sentetik doğrulama

Rastgelelik tohumu 42 olarak ayarlandı. İki modelde de 4.096 eğitim, 1.200 kalibrasyon ve 900 doğrulama kaydı kullanıldı. Doğrulamada 720 normal ve 180 anormal örnek bulunuyor. Üretici ARP veya DHCP sayılarını artırıyor. Bu dağılım sahadaki saldırı davranışlarını temsil etmez.

| Deney | TP | FP | FN | TN | Duyarlılık | Kesinlik | FPR | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| demo-baseline | 51 | 11 | 129 | 709 | %28,33 | %82,26 | %1,53 | 0,421 |
| demo-log1p | 15 | 12 | 165 | 708 | %8,33 | %55,56 | %1,67 | 0,145 |

Her iki deneyde de eşik, kalibrasyon puanlarının 99. yüzdeliği. Temel modelde 97,5. yüzdeliğe inildiğinde duyarlılık %40,00 ve FPR %4,03 oluyor. Bu örnek, eşik seçiminin maliyetini gösteriyor. Gerçek trafik için karar verilmedi. Sürüm paketleri ve tam doğrulama raporları `examples/pretrained/` altında.

## İlk gerçek deney · Planlandı

Önce ham sayısal değerler ve log1p dönüşümü karşılaştırılacak. Ana soru, aynı yanlış pozitif bütçesinde ARP ve DHCP için daha fazla anomali yakalanıp yakalanmadığı. Kararı vermeden önce normal ve saldırı etiketlerinin hangi kayıtlarda doğrulandığını yazın. Önceki pilotun testte kullandığı oturumları yeni bir bağımsız test olarak saymayın.

## Yeni deney için kopyalanacak kayıt

- Tarih, sorumlu, Git commit ve sürüm
- Hipotez ve değiştirilen tek unsur
- Veri kimliği, şema ve oturum ayrımı
- Etiket doğrulaması ve elenen satırlar
- Önceden belirlenen FPR sınırı ve asgari duyarlılık
- Doğrulama sonuçları, sınıf başına duyarlılık ve karışıklık matrisi
- Hata örnekleri ve açıklanamayan farklar
- Karar, gerekçe ve sonraki adım
- Yalnızca son seçim için bağımsız test çıktısı
