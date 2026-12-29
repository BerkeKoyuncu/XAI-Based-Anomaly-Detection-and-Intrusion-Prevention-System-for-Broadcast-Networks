# Deney günlüğü

## 17 Aralık 2026 · Sentetik doğrulama

Rastgelelik tohumu 42 olarak ayarlandı. İki modelde de 4.096 eğitim, 1.200 kalibrasyon ve 900 doğrulama kaydı kullanıldı. Doğrulamada 720 normal ve 180 anormal örnek bulunuyor. Üretici ARP veya DHCP sayılarını artırıyor. Bu dağılım sahadaki saldırı davranışlarını temsil etmez.

| Deney | TP | FP | FN | TN | Duyarlılık | Kesinlik | FPR | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| demo-baseline | 51 | 11 | 129 | 709 | %28,33 | %82,26 | %1,53 | 0,421 |
| demo-log1p | 15 | 12 | 165 | 708 | %8,33 | %55,56 | %1,67 | 0,145 |

Her iki deneyde de eşik, kalibrasyon puanlarının 99. yüzdeliği. Temel modelde 97,5. yüzdeliğe inildiğinde duyarlılık %40,00 ve FPR %4,03 oluyor. Bu örnek, eşik seçiminin maliyetini gösteriyor. Gerçek trafik için karar verilmedi. Sürüm paketleri ve tam doğrulama raporları `examples/pretrained/` altında.

## BCCC-DLLayer-IDS-2025 · Deneyler 001–006

[Komutlar ve veri hazırlama](../experiments/bccc/README.md). Aşağıdaki değerler yerel doğrulama çıktılarından aktarılmıştır. Test kümesi değerlendirilmedi. Etiketler veri kümesinden alındı, paket düzeyinde bağımsız olarak doğrulanmadı.

- Eğitim 9 Temmuz (448.543), kalibrasyon 10 Temmuz (453.627). İki küme de yalnızca normal kayıtlardan oluşuyor.
- Doğrulama 28 Temmuz, 29 Temmuz ve 4 Ağustos (958.079 normal, 65.663 saldırı). Test için 11 Ağustos ve 7 Ağustos ayrıldı.
- Okunabilen 3.020.047 kayıttan negatif süreli 6.655 kayıt elendi. Üç dosya kısmen okunabildi.
- Deep Autoencoder, Adam, 50 epoch, 512 örnekli gruplar, öğrenme oranı 0,001. İlk karşılaştırmada rastgelelik tohumu 42.

### Normal kalibrasyon puanlarının 99. yüzdeliği

Her model kendi kalibrasyon eşiğini kullanır. Oranlar yüzde olarak verilmiştir.

| Deney | Değişiklik | TP | FP | Kesinlik | Duyarlılık | FPR | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| 001 | 18 özellik, z4 | 13.215 | 22.473 | 37,03 | 20,13 | 2,35 | 26,08 |
| 002 | Log1p, z4 | 16.080 | 17.830 | 47,42 | 24,49 | 1,86 | 32,30 |
| 003 | Log1p ve protokol ağırlıkları | 13.812 | 20.125 | 40,70 | 21,03 | 2,10 | 27,73 |
| 004 | Log1p, 22 özellik | 15.583 | 19.328 | 44,64 | 23,73 | 2,02 | 30,99 |
| 005-z2 | Log1p, 18 özellik, z2 | 14.854 | 15.212 | 49,41 | 22,62 | 1,59 | 31,03 |
| 005-z8 | Log1p, 18 özellik, z8 | 17.750 | 20.580 | 46,31 | 27,03 | 2,15 | 34,14 |

002 üzerinde protokole göre ayrı eşikler denenince TP 9.929'a ve FP 17.270'e indi. Bu yaklaşım sonraki eğitimlere taşınmadı. 004'te eklenen dört özellik, aynı oturumdaki normal bir girdiyle birebir eşleşen saldırı kaydı sayısını 21.150'den 21.083'e düşürdü.

### 006 · z4 ve z8 karşılaştırması

İlk deneydeki 42 ile ek tekrarlar 43 ve 44 aynı doğrulama kümesini kullanır. Duyarlılık ve F1 için her modelin eşiği doğrulama kümesinin tamamında en fazla %1 yanlış pozitif oranı sağlayacak şekilde seçildi. Bu keşif eşikleri dağıtım için kalibre edilmedi. Ortalama kesinlik (AP) tüm eşikleri kapsar. Tüm değerler yüzdedir.

| Tohum | Boyut | Duyarlılık | F1 | AP | ARP Spoof duyarlılığı | Aynı oturumda FPR |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 4 | 21,457 | 31,543 | 26,099 | 0,652 | 1,180 |
| 42 | 8 | 22,824 | 33,220 | 32,402 | 0,916 | 1,470 |
| 43 | 4 | 24,289 | 34,979 | 29,052 | 1,242 | 1,487 |
| 43 | 8 | 24,167 | 34,834 | 34,636 | 1,103 | 1,639 |
| 44 | 4 | 22,017 | 32,234 | 29,970 | 0,761 | 1,212 |
| 44 | 8 | 25,987 | 36,972 | 34,983 | 1,351 | 1,561 |

z8 üç tekrarda AP, iki tekrarda F1 açısından daha yüksek sonuç verdi. ARP Spoof oturumunda altı model de normal kayıtları saldırı kayıtlarından daha sık işaretledi. z8 araştırma adayı olarak kaldı. Etkin model değiştirilmedi.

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
