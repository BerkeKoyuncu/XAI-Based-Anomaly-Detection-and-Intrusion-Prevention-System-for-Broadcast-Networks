"""Öznitelik adlarının Türkçe karşılıkları ve birimleri."""

LABELS = {
    "time_delta": ("akış süresi", "sn"),
    "num_frame": ("çerçeve sayısı", ""),
    "sum_frame_len": ("toplam çerçeve uzunluğu", "bayt"),
    "sum_frame_len_div_time": ("trafik hızı", "bayt/sn"),
    "mean_frame_len": ("ortalama çerçeve uzunluğu", "bayt"),
    "max_frame_len": ("en büyük çerçeve uzunluğu", "bayt"),
    "min_frame_len": ("en küçük çerçeve uzunluğu", "bayt"),
    "std_frame_len": ("çerçeve uzunluğu standart sapması", "bayt"),
    "num_arp_frame": ("ARP çerçeve sayısı", ""),
    "arp_request_count": ("ARP istek sayısı", ""),
    "arp_reply_count": ("ARP yanıt sayısı", ""),
    "arp_gratuitous_count": ("karşılıksız ARP sayısı", ""),
    "num_dhcp_frame": ("DHCP çerçeve sayısı", ""),
    "num_stp_frame": ("STP çerçeve sayısı", ""),
    "num_cdp_frame": ("CDP çerçeve sayısı", ""),
    "num_llc_frame": ("LLC çerçeve sayısı", ""),
    "num_loop_frame": ("döngü (loop) çerçevesi sayısı", ""),
    "l2_protocol_diversity": ("protokol çeşitliliği", ""),
}


def label(name):
    return LABELS.get(name, (name, ""))
