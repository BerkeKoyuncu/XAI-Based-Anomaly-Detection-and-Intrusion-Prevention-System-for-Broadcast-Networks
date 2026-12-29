# bccc-006-s44-z8 · Deep Autoencoder

Araştırma için dışa aktarılan 18 özellikli Log1p modeli. Dar katman 8, tohum 44. Karar eşiği normal kalibrasyonun 99. yüzdeliğidir. Doğrulama sonuçları validation.json içinde. Bağımsız test yapılmadı. ARP Spoof duyarlılığı düşük olduğundan otomatik engelleme için kullanılmamalıdır.

Proje kökünde bağımlılıklar kurulduktan sonra sentetik örnekle çalıştırın.

```powershell
python main.py --runs models/pretrained predict bccc-006-s44-z8 examples/window.json
```

Komut models/pretrained/analysis.jsonl dosyasına yerel kayıt ekler. Eğitim verileri ve açıklama için kullanılan arka plan satırları pakette bulunmaz.
