# Ağ trafiğinde anomali tespiti

**v0.3.0 · Ortak altyapı ve anomali tespiti**

İlk hedef, aynı veri ayrımında iki modeli eğitip bir değişikliğin etkisini ölçmek. Klasörde gerçek BCCC verisi veya önceki pilotun ağırlıkları yok. Hazır örnek modeller sentetik verilerle eğitildi. Gerçek veriye geçmek için [veri kılavuzunu](docs/veri.md) kullanın.

## Windows'ta başlama

Arşivi açın. Python 3.12 (64 bit) ve Python Launcher kuruluysa **demo.cmd** dosyasını çalıştırın. Betik yerel sanal ortam oluşturur, paketleri indirir, testleri çalıştırır, iki model eğitir ve örnek bir karar üretir. Her çalıştırmada yeni bir `runs/try-…` klasörü açar. İlk kurulum internet bağlantısı gerektirir.

PowerShell üzerinden aynı işlemleri adım adım yapmak için proje kökünde aşağıdaki komutları çalıştırın. Betiği kullandıysanız kurulumu tekrarlamanız gerekmez.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m unittest discover -v
python main.py demo
python main.py predict demo-baseline examples/window.json
```

Yeni PowerShell penceresinde proje köküne girip yalnızca `$env:Path` satırını tekrarlayın. Linux'ta `python3.12 -m venv .venv` ve `source .venv/bin/activate` ardından kurulum satırlarında `python -m pip` kullanın. macOS'ta CPU deposu adımını atlayıp doğrudan gereksinim dosyasını kurun.

Hazır modelleri eğitim yapmadan karşılaştırmak için kurulumdan sonra şu komutu çalıştırabilirsiniz.

```console
python main.py --runs examples/pretrained compare demo-baseline demo-log1p
```

Her sürüm kendi dizininde kalır. Tekrar denemek için `python main.py --runs runs/ikinci demo` kullanın. Üretilen dosyalar önceki deneyin üzerine yazılmaz.

## Nereye bakmalı?

| Konum | İçerik |
|---|---|
| src/common | Paylaşılan şemalar, karar doğrulaması, UUIDv7, dosya ve kayıt işlemleri |
| src/data | CSV ve ZIP içe aktarma, veri ayrımı, Ethernet PCAP/PCAPNG, sentetik veri |
| src/anomaly | PyTorch DAE, eğitim, kalibrasyon, değerlendirme, karar ve sürüm yönetimi |
| src/api.py | FastAPI ile yerel sağlık ve analiz uçları |
| configs | Karşılaştırılacak temel model, log1p ve paket penceresi ayarları |
| data/raw ve data/processed | Orijinal ve işlenmiş kayıtlar için ayrı yerel dizinler |
| runs | Sürüm paketleri, değerlendirme sonuçları ve analiz günlüğü |
| examples | Örnek girdi, dosya rolü şablonu, iki sentetik model |
| [reports/deneyler.md](reports/deneyler.md) | Gerçekleştirilen denemeler ve yeni deney şablonu |
| [docs/veri.md](docs/veri.md) | BCCC ve kayıtlı paketler için çalışma adımları |
| [docs/gelistirme.md](docs/gelistirme.md) | Ekip düzeni, API, kabul ve geri dönüş işlemleri |
| db ve tests | PostgreSQL başlangıç taslağı ve otomatik kontroller |

## Önceki pilotla süreklilik

BCCC akış modeli 18 → 32 → 16 → 4 → 16 → 32 → 18 katmanlarına sahip. Gizli katmanlarda ReLU ve çıkışta doğrusal katman kullanılıyor. Adam, 0,001 öğrenme oranı, 512 örneklik grup ve 50 eğitim turu başlangıç ayarları. Eğitim kümesinden hesaplanan ortalama ve standart sapma kullanılıyor. Sabit özniteliklerde bölen 1. Puan, ölçeklenmiş uzaydaki ortalama karesel yeniden oluşturma hatası. Yalnızca puan eşikten büyükse karar anormal.

Kod önceki pilotun bilinen ayarlarından yeniden kuruldu. Yeni sürüm geçersiz sayısal satırları sayıp ayırıyor ve varsayılan olarak tüm uygun kayıtları kullanıyor. Eski beşte bir örnekleme, üst sınır ve medyanla doldurma yöntemi uygulanmıyor. Bu sebeple eski puanlarla doğrudan kıyas yerine önce aynı veri üzerinde yeni bir başlangıç ölçümü yapın.

## Sınırlar

Kayıtlı veri ve tek kullanıcılı geliştirme ortamı hedeflendi. Sınıflandırıcı için arayüz, XAI için referans örnekleri ve sürüm bağlantısı mevcut. 1D-CNN, SHAP, canlı izleme, alarm ve olay iş akışları, web paneli, otomatik müdahale ve çalışan PostgreSQL bağlantısı bu sürümün dışında. Sistem ağ üzerinde işlem yapmaz.
