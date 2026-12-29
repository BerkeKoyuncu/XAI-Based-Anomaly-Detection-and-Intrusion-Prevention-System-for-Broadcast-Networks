# BCCC deneyleri 001–006

Komutları proje kökünde, bağımlılıkları kurulmuş sanal ortamda çalıştırın. İlk deneyler Windows üzerinde Python 3.13.4 ve PyTorch 2.9.1 CPU ile yürütüldü. [Sonuçlar ve değerlendirme koşulları](../../reports/deneyler.md).

## bccc-v2 verisi

Hazır `data/processed/bccc-v2` veriniz varsa hazırlığı atlayın. Sıfırdan başlamak için kullanım izniniz olan arşivi `data/raw/BCCC_CSVs.zip` konumuna koyun. 004 ayrıca bu arşivi ve `data/raw/bccc-v2-clean/preprocessing.json` dosyasını kullanır.

```powershell
python -u experiments/bccc/prepare_v2.py
```

Bu betik ilk deneydeki iki hazırlık adımını birleştirir. 9 ve 10 Temmuz ile 7 Ağustos dosyalarında ilk okumada karakter kodlama hatası görüldü. Aynı satırları kullanmak için yedi dosyanın okunan kayıt sayıları sabittir. Betik sadece gözlemlenen bölümleri işler. ARP yokken üç ARP sayacındaki −100 ve tek çerçeveli kayıtta standart sapmadaki −100 sıfıra çevrilir. Süre sıfırken tanımsız hız yerine yalnızca pozitif süreli eğitim kayıtlarındaki geçerli hızların medyanı kullanılır. Standart hazırlama işlemi negatif süreleri eler.

Betik mevcut çıktıların üzerine yazmaz. Deneydeki Windows dizin dosyasının SHA-256 özeti farklıysa yeni veriyi kabul etmez. Kaynak sürümü, satır sonları ve bağımlılık sürümleri özeti etkileyebilir. Bu durumda önce arşivi ve ortamı karşılaştırın. Test oturumları ayrı tutulur ve aşağıdaki komutlarda değerlendirilmez.

## 001–003 · Eğitim ve doğrulama

Her komutu yalnızca karşılık gelen çıktı yoksa çalıştırın. `RUNS_DIR` için varsayılan `runs` dizinini kullanın. 003 dışında protokol ağırlıklandırması kapalıdır. 003 her eğitim örneğinin MSE değerini grubunun kayıt sayısının ters kareköküyle orantılı olarak ağırlıklandırır. Ağırlık ortalaması 1'dir. `loss.csv` karşılaştırma için ağırlıksız eğitim MSE değerini saklar.

```powershell
python main.py train bccc-001 data/processed/bccc-v2 --config configs/baseline.json
python main.py evaluate bccc-001 data/processed/bccc-v2 --split validation
python main.py train bccc-002 data/processed/bccc-v2 --config configs/log1p.json
python main.py evaluate bccc-002 data/processed/bccc-v2 --split validation
python main.py train bccc-003 data/processed/bccc-v2 --config configs/log1p-balanced.json
python main.py evaluate bccc-003 data/processed/bccc-v2 --split validation
python main.py compare bccc-001 bccc-002 bccc-003
```

## 004–006 · Öznitelikler, dar katman ve tekrarlar

004 ve 005, 002 paketini kullanır. 006, 002 ile birlikte 005'in z8 paketini kullanır. 004'ün çıktısı ayrı bir araştırma modelidir. Betikler etkin model seçimini değiştirmez.

```powershell
python -u experiments/bccc/bccc_004_audit.py
python -u experiments/bccc/bccc_004.py incele
python -u experiments/bccc/bccc_004.py egit
python -u experiments/bccc/bccc_005.py durum
python -u experiments/bccc/bccc_005.py egit
python -u experiments/bccc/bccc_006.py durum
python -u experiments/bccc/bccc_006.py egit
```

Yerel raporlar sırasıyla `runs/bccc-004-study/model/validation.json`, `runs/bccc-005-study/comparison.json` ve `runs/bccc-006-study/comparison.json` altında oluşur. Ham CSV'leri, profilleri, model paketlerini ve çalışma dizinlerini Git'e eklemeyin.
