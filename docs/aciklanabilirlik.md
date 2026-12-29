# Açıklanabilirlik modülü

`src/explain` anormal kararını veren model paketini yükler ve ölçeklenmiş MSE puanını özniteliklere dağıtır. Kararı, eşiği ve mevcut modülleri değiştirmez.

| Dosya | Görev |
|---|---|
| methods.py | SHAP DeepExplainer, GradientExplainer, Integrated Gradients, yeniden oluşturma hatası |
| reference.py | 100 normal eğitim kaydı ve %1–%99 aralığı, yerel saklama |
| sources.py | Orijinal CSV klasörünü veya hazır bccc-v2 verisini okuma, modelle uyum kontrolü |
| service.py | Açıklama kaydı, 2 saniye sınırı, model sürümü kontrolü, sınırlı kuyruk |
| text.py, labels.py | Şablonla Türkçe özet |
| validate.py | Doğrulama raporu ve referans dosyası üretimi |
| show.py | Tek kaydın kararı ve açıklaması |

## Çalıştırma

Proje kökünde, sanal ortam açıkken:

```powershell
python -m pip install -r requirements.txt -r requirements-xai.txt
python -m unittest tests.test_explain
python -m src.explain.validate models/pretrained/bccc-006-s44-z8 --csv "C:\...\CSVs\CSVs" --extra
python -m src.explain.show models/pretrained/bccc-006-s44-z8 examples/window.json --reference runs/xai/bccc-006-s44-z8/reference.npz
```

`--csv` dizini `Benign`, `ARP_Spoof` gibi klasörleri içermelidir. Hazır veri varsa `--data data/processed/bccc-v2` kullanılır. `--extra`, doğrulama kümesinde olmayan altı saldırı türünü keşif amacıyla ekler.

Sonuçlar `runs/xai/<model>` altında oluşur: `rapor.md`, `xai.json`, `examples.json`, `reference.npz`. `reference.npz` gerçek trafik kayıtları içerir, paylaşılmamalıdır. `runs` klasörü Git dışındadır.

## Güvenlik kontrolleri

1. Eğitim kayıtlarının ortalama ve standart sapması modelin ölçekleyicisiyle uyuşmalıdır.
2. TP, FP, TN ve FN sayıları paketteki `validation.json` ile uyuşmalıdır. Kayıtların en fazla on binde biri kadar fark "yakın" olarak bildirilir, fazlası işlemi durdurur.
3. Test oturumları (ARP_Spoof/Aug11, DHCP_spoof/Aug7) okunmaz.

## Ölçüm kararları

- Değiştirme deneyi yalnızca alarm verilen kayıtlarda yapılır. Aynı girdinin kopyaları bir kez sayılır.
- Rastgele seçim kayıt başına 100 kez yapılır. SHAP ayrıca hata payı en büyük ve normalden en çok sapan özniteliklerle karşılaştırılır.
- Değiştirilen öznitelikler, kalan öznitelikleri en çok benzeyen normal kayıttan birlikte alınır. Medyana çekme yöntemi ilk dönemle kıyas için korunur.
- Süre sınırı aşılınca sonuç beklenmez ve `timed_out` yazılır. Arka plandaki hesap zorla durdurulamaz.
