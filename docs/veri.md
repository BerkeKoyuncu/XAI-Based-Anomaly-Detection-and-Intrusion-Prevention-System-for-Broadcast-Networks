# Veriyi hazırlama ve ilk karşılaştırma

## 1. Kaynağı inceleyin

BCCC arşivini `data/raw/CSVs.zip` konumuna koyun. ZIP açılmadan okunabilir. Aynı komutlara doğrudan CSV klasörü de verebilirsiniz. UTF-8 veya UTF-8 BOM, virgül ayırıcı, benzersiz başlıklar ve `label` sütunu beklenir.

```console
python main.py inspect data/raw/CSVs.zip data/bccc-v1.json --labels
```

Bu komut başlıkları, eksik alanları, olası bağlantı kimliği sütunlarını ve her dosyanın etiket sayılarını gösterir. Büyük arşivlerde ilk hızlı kontrol için `--labels` seçeneğini çıkarın. Çıktıdaki sayılar ham satır sayılarını gösterir. Adlar büyük/küçük harfe duyarlıdır. Kaynakta zaman birimini kontrol edin. Birim değişirse yeni şema oluşturun.

## 2. Dosya rollerini sabitleyin

Oluşan JSON içindeki `files` listesini inceleyin. [Örnekteki](../examples/manifest.example.json) dosya ve etiket adları temsilidir. `normal_label` ve `attack_labels` değerlerini doğrulanan satır etiketlerine göre yazın. Bilinmeyen etiketi otomatik olarak saldırıya çevirmeyin. Aynı kayıt oturumunun parçalarına aynı `session` değerini verin. Dosya adı varsayılan bir öneridir.

| role | Kullanım |
|---|---|
| train | Kaynağı doğrulanmış normal satırlarla ölçek ve DAE öğrenilir. |
| calibration | Eğitimden ayrı normal örneklerden karar eşiği hesaplanır. |
| split | Gerektiğinde aynı güvenilir kaydı bağlantı kimliğine göre yaklaşık %80 eğitim ve %20 kalibrasyona ayırır. |
| validation | Model ve eşik seçimi için ayrı normal ve anormal etiketli oturumlar. |
| test | Seçim tamamlanana kadar ayrılan bağımsız kayıtlar. |
| ignore | Boş veya kapsam dışı dosyalar. Gerekçeyi deney günlüğüne yazın. |

İlk üç rol için `trusted_normal` ancak kaynak incelendikten sonra `true` yapılır. Bu dosyalardaki saldırı etiketleri yine dışarıda bırakılır. Girdi vektörüne etiket, dosya adı, oturum veya bağlantı kimliği girmez.

Önceki 9 Temmuz kaydı doğrulanırsa `split` seçilebilir. `group_column` alanına gerçek bağlantı sütununun adını yazın. Sabit tohumlu SHA-256 ayrımı bağlantının bütün satırlarını birlikte tutar. Aynı gün içindeki bu ayrımın zamansal bağımlılık riski sürer. Mümkünse ayrı oturumlar kullanın. 10 Temmuz dahil daha önce sonuçları incelenen kayıtları geçmiş karşılaştırma için saklayın. Nihai değerlendirmede daha önce kullanılmamış oturumlar tercih edin. Yeni doğrulama ve test oturumları yoksa sonuçları keşif deneyi olarak raporlayın.

## 3. Veriyi bir kez hazırlayın

```console
python main.py prepare data/raw/CSVs.zip data/bccc-v1.json data/processed/bccc-v1
```

Her seferinde en fazla 25.000 seçili satır işlenip NPZ parçaları yazılır. Eğitimde seçilen normal matris belleğe alınır. `index.json` içindeki dosya bazlı sayıları, SHA-256 özetlerini ve rollerini kontrol edin. Yanlış sütun sayısı, eksik veya negatif değer, sonsuz değer ve sıfır çerçeve sayısı dışlanır. Bazı kaynaklarda negatif değer özel bir anlam taşıyabilir. Dışlanan kayıtlar belirli bir etikette yoğunlaşıyorsa önce kaynağı inceleyin. Bozuk CSV sözdizimi, eksik sütun veya tanımsız etiket hazırlığı durdurur. Aynı dosyanın birebir kopyaları ve farklı rollere verilen aynı oturum reddedilir. Kısmi örtüşmelerin ve farklı adla verilen aynı oturumun kontrolü ekipte kalır.

## 4. İki yeni sürüm oluşturun

```console
python main.py train bccc-001 data/processed/bccc-v1 --config configs/baseline.json
python main.py train bccc-002 data/processed/bccc-v1 --config configs/log1p.json
python main.py evaluate bccc-001 data/processed/bccc-v1
python main.py evaluate bccc-002 data/processed/bccc-v1
python main.py compare bccc-001 bccc-002
```

İlk deneyde yalnızca log1p değişiyor. Her sürümde `loss.csv`, `config.json`, `dataset.json`, `weights.npz`, `profile.json`, `calibration.json` ve `bundle.json` saklanır. `validation.json` içinde genel sonuçlar, etiket ve dosya kırılımları ile beş eşiğin etkisi bulunur. Tanımsız ölçüler JSON null olur. Eşik yüzdeliği normal kalibrasyon örneklerinden hesaplanır. Farklı bir eşik için yapılandırmayı kopyalayın, `threshold_quantile` alanını değiştirin ve yeni sürüm eğitin.

Önceden kararlaştırılan FPR sınırını sağlayan modellerin ARP ve DHCP duyarlılıklarını ayrı inceleyin. Bir sınıfta iyileşme diğerindeki düşüşü gizleyebilir. Nihai model seçildiğinde yalnızca o sürüm için test çalıştırın. Örnek komut ilk sürümün seçildiğini varsayar.

```console
python main.py evaluate bccc-001 data/processed/bccc-v1 --split test
```

## 5. Ayrı paket penceresi deneyi

```console
python main.py windows data/raw/oturum01.pcapng data/processed/oturum01 --seconds 2 --history 60
```

Tek arayüzlü, zaman sıralı Ethernet PCAP veya PCAPNG beklenir. Her dosya ayrı oturumdur. İlk paket pencereyi başlatır. Aralıklar sol kapalı ve sağ açıktır. Boş aralıklar atlanır. Son pencere tamamlandığı doğrulanamadığı için yetersiz sayılır. Okunamayan destekli paketler pencereyi geçersiz kılar. Bu ilk okuyucu IPv4 DHCP mesaj türleri 1–8 ve ARP istek/yanıtlarını işler. Yakalama uzunluğu kullanılır. Karmaşık kapsüllemeler ve çok arayüzlü yakalamalar doğrulanmadı.

`windows.jsonl` kalite bilgisiyle tüm üretilen pencereleri içerir. Geçerli satırlar `features.csv` içine etiketsiz çıkar. Etiketleri doğrulanmış zaman aralıklarıyla eşleyin. Karışık ve belirsiz pencereleri ayrıca kaydedin. Farklı oturumlardaki etiketli CSV'leri ayrı adlarla bir dizine kopyalayın. İlk pencerede tüm kaynaklar yeni sayılır. Devamında önceki geçerli pencerelerde son 60 saniyede gözlenen kaynak MAC adresleri referans alınır.

```console
python main.py inspect data/raw/windows data/windows-v1.json --schema broadcast.v1.2s.60s --labels
```

Dosya rollerini belirleyip aynı hazırlık adımlarını uygulayın. Model için `configs/windows.json` seçin. Pencere süresini veya geçmiş uzunluğunu değiştirirseniz sürüm dizesini de güncelleyin. 20 öznitelikli bu model sadece kendi şemasındaki pencereleri kabul eder.
