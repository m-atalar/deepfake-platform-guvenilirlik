"""Dosyanin kendi beyani: C2PA icerik kimligi ve IPTC "dijital kaynak turu" alani.

Gemini gibi araclar urettikleri dosyaya "bu icerik yapay zeka urunu" kaydi ekleyebiliyor.
Burada yalnizca kaydin VARLIGI okunur; dijital imza DOGRULANMAZ. Kayit silinebilir ya da taklit
edilebilir (WhatsApp'tan gecen dosyada kalmaz). Kaydin olmamasi hicbir sey kanitlamaz.
"""
import re

SOURCE_TYPE = re.compile(rb"digitalsourcetype/([A-Za-z]+)")
AI_TYPES = {
    "trainedAlgorithmicMedia": "yapay zekâ ile üretilmiş",
    "compositeWithTrainedAlgorithmicMedia": "yapay zekâ ile düzenlenmiş",
}


def inspect(data):
    """Dosya baytlari -> {"c2pa": bool, "yz": str ya da None, "google": bool}."""
    found = {m.decode() for m in SOURCE_TYPE.findall(data)}
    c2pa = b"jumb" in data and b"c2pa" in data
    return {
        "c2pa": c2pa,
        "yz": next((label for key, label in AI_TYPES.items() if key in found), None),
        "google": c2pa and b"Google LLC" in data,
    }


def describe(source):
    """Rapor ve arayuz icin tek cumle."""
    if source["yz"]:
        signer = " Sertifika bilgisinde “Google LLC” adı geçiyor." if source["google"] else ""
        kind = "C2PA içerik kimliği" if source["c2pa"] else "üstveri"
        return f"Dosyadaki {kind}, görselin {source['yz']} olduğunu beyan ediyor.{signer}"
    if source["c2pa"]:
        return "C2PA içerik kimliği var; yapay zekâ beyanı okunamadı."
    return "Yapay zekâ beyanı yok (kayıt silinmiş olabilir; yokluğu bir şey kanıtlamaz)."
