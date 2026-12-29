"""Şablonla Türkçe özet. Her değer açıklama kaydından gelir, nedensellik bildirilmez."""

from .labels import label
from .methods import RESIDUAL


def number(v):
    s = f"{v:,.0f}" if abs(v) >= 100 or v == int(v) else f"{v:.2f}"
    return s.replace(",", " ").replace(".", ",")


POSITION = {"above": "normal aralığın üstünde", "below": "normal aralığın altında", "within": "normal aralıkta"}


def summary(e, max_features=3):
    if e.error == "not_anomalous":
        return "Bu kayıt için açıklama üretilmedi, çünkü anormal kararı yok."
    if e.status == "timed_out":
        return "Açıklama süre sınırında tamamlanamadı. Alarm ve karar bu durumdan etkilenmez."
    if e.status != "produced":
        return "Açıklama üretilemedi. Alarm ve karar bu durumdan etkilenmez."
    head = "Bu kayıt anormal olarak değerlendirildi"
    if e.threshold:
        head += f" (puan eşiğin {number(round(e.score / e.threshold, 1))} katı)"
    top = [f for f in e.features if f.phi > 0][:max_features]
    if not top:
        return head + ". Puanı yükselten belirgin bir öznitelik bulunmadı."
    parts = []
    for f in top:
        name, unit = label(f.name)
        unit = f" {unit}" if unit else ""
        if f.imputed:
            parts.append(f"{name} (ölçülemedi, tamamlanmış değer kullanıldı)")
        else:
            parts.append(
                f"{name} (gözlenen {number(f.value)}{unit}, normal aralık "
                f"{number(f.low)}–{number(f.high)}{unit}, {POSITION[f.position]})"
            )
    verb = (
        "Model tarafından en hatalı yeniden oluşturulan öznitelikler"
        if e.method == RESIDUAL
        else "Puanı en çok yükselten öznitelikler"
    )
    return f"{head}. {verb}: " + "; ".join(parts) + "."
