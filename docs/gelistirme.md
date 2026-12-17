# Ortak çalışma ve entegrasyon

## Her değişiklikte

1. Tek bir soru seçin. Örneğin aynı FPR sınırında DHCP duyarlılığını yükseltmek.
2. Veri ayrımını ve kabul ölçütlerini deneyden önce kaydedin. Ekipte aynı hazırlanan veri kimliğini kullanın.
3. Geliştirmeyi ayrı Git dalında yapın. Örneğin `feat/dae-log1p` veya `fix/schema-order`. Ortak şemayı değiştiren kişi tüketen modüllere de uyumluluk testi ekler.
4. `python -m unittest discover -v` komutunu çalıştırın. Değişen tek unsuru ve doğrulama sonucunu [deney günlüğüne](../reports/deneyler.md) yazın. İkinci ekip üyesi veri sızıntısı ve tekrarlanabilirlik kontrolü yapsın.
5. Başarılı adayı sürümlendirin. Gerçek ham verileri, profilleri, model ağırlıklarını ve kişisel ağ kayıtlarını ortak Git geçmişine eklemeyin. Yalnızca onaylanan anonim raporları paylaşın. Projede GitHub Actions için test tanımı var. Uzak depo oluşturulmadı.

## Modüllerin birleştiği yer

| Sözleşme | Üreten | Kullanan |
|---|---|---|
| FeatureWindow | Veri hazırlama | DetectionService |
| DetectionResult | DetectionService | Kayıt, alarm ve açıklama modülleri |
| AnalysisRecord | API veya CLI | JsonlSink ve ileride PostgreSQL |
| Prediction | İlerideki sınıflandırıcı | Yalnızca anormal karar sonrası kategori çözümü |
| ModelBundle | Eğitim ve kalibrasyon | ModelManager, tespit ve ileride XAI |

Ortak nesneler `src/common/contracts.py` içinde, aktarım şeması [analysis.schema.json](analysis.schema.json) dosyasında. Yeni analiz aynı pencereye ait olsa da yeni UUIDv7 alır. JSONL satırı pencereyi ve kararı birlikte saklar. Açıklama bileşeni kararın `model_version` değerinden özgün paketi yüklemeli ve ölçeklenmiş MSE puanını açıklamalıdır. Model değiştiğinde eski açıklamalar için yeni model kullanılmamalıdır. Referans profili 64 adede kadar normal eğitim örneği içerir. Özel veri gibi koruyun.

- `normal` için puan eşikten küçük veya eşit.
- `anomalous` için puan eşikten büyük. Güvenilir sınıf yoksa kategori `unknown_anomaly`. Tespit kendi başına alarm veya müdahale oluşturmaz.
- `unevaluated` için geçerli puan yoktur. Hata kodu incelenir. Model yokluğu veya şema uyuşmazlığı normal karara çevrilmez.

## Yerel API

Önce proje kökünde sanal ortamı seçin. Örnek komut hazır sentetik sürümü açıkça seçer.

```powershell
$env:RUNS_DIR = "examples/pretrained"
$env:MODEL_VERSION = "demo-baseline"
python -m uvicorn src.api:create_app --factory --host 127.0.0.1 --port 8000
```

[API ekranında](http://127.0.0.1:8000/docs) önce GET /health, ardından POST /v1/detect işlemini açın. [Örnek pencereyi](../examples/window.json) gönderin. Biçim hataları HTTP 422 döndürür. Okunabilen ama modelle uyuşmayan pencereler için hata içeren analiz kaydı yazılır. Kayıt yazma hatası HTTP 503 döndürür. API tek yerel süreç için tasarlanmıştır. Kimlik denetimi ve erişim rolleri eklenene kadar dış ağa açmayın. Analizler RUNS_DIR dizinindeki `analysis.jsonl` dosyasına eklenir.

## Model yönetimi

Yeni model kendiliğinden etkinleşmez. `compare` aynı veri kimliğine sahip sürümlerin doğrulama raporlarını karşılaştırır. Etkinleştirmeden önce önceki modelle farkı belgeleyin. Aşağıdaki sayılar yalnızca komut örneğidir. Gerçek hedefleri ekip önceden belirler.

```console
python main.py activate bccc-001 --max-fpr 0.02 --min-recall 0.70 --reason "Dogrulama toplantisi 01"
python main.py rollback
```

Geri dönüş için daha önce etkinleştirilen en az iki sürüm gerekir. Demo sürümleri normal etkinleştirme yolunda reddedilir. Yerel kayıt tek yazıcı varsayar. Dosya özetleri kazara değişiklikleri bulur. Yetkilendirme ve imzalı dağıtım henüz yoktur. Etkin modeli kullanan API için PowerShell'de `Remove-Item Env:MODEL_VERSION, Env:RUNS_DIR -ErrorAction SilentlyContinue` çalıştırıp servisi yeniden başlatın. Süreç başlarken bir sürümü sabitler.

## SRS ve SDD takibi

| Gereksinim | Bu sürümde | Sonraki doğrulama |
|---|---|---|
| YUO-04–09 | Ethernet okuyucu, iki şema, pencere ve kalite kontrolleri | Gerçek PCAP kayıtlarıyla protokol ve eksik veri analizi |
| YUO-10–12 | DAE, MSE, ayrık kalibrasyon ve üç karar | Bağımsız BCCC ve laboratuvar doğrulaması |
| YUO-13 | Kategori arayüzü ve bilinmeyen anomali | Etiket kapsamı yeterliyse koşullu sınıflandırıcı |
| YUO-25–28 | Etiket bazlı ölçüler, referans profili, sürüm ve geri dönüş | Dağılım takibi, dışarıda bırakılan saldırı deneyleri |
| YAG-03–05, VTB-05–07 | Girdi ve karar ilişkisi, dosya deposu, SQL taslağı | Gerçek PostgreSQL geçişi ve asenkron açıklama |
| PER-01–05 | Yerel çıkarım süresi | İlk paketten karara kadar gecikme, yük, kaynak ve kayıp testleri |

Sıradaki geliştirme sırası önce gerçek BCCC kayıtlarıyla başlangıç ölçümü, ardından yanlış negatiflerin etiket ve dosya bazında incelenmesi, sonrasında paket pencereleri ve XAI bağlantısı. Çıkarım süresinden uçtan uca gecikme sonucu çıkarılamaz. PER-02 için ilk ilgili paketin alım anı, pencerenin kapanışı, bekleme ve karar zamanları birlikte ölçülmelidir.
