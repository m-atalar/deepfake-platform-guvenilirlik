# Sosyal medyada yeniden sıkıştırılan görüntülerde deepfake tespiti

YZM365 Adli Bilişim dersi projesi. Hazır deepfake dedektörlerinin WhatsApp ve Telegram
paylaşımından sonra ne kadar dayanıklı ve güvenilir olduğunu inceler.

## Yöntem
- 300 tam kare (150 gerçek, 150 sahte; 200 FaceForensics++ test, 100 Celeb-DF v2 test).
- Kareler masaüstü uygulamalarından "fotoğraf" olarak WhatsApp ve Telegram'a gönderilip indirildi.
- 100 görsellik alt küme ikinci kez paylaşıldı (WA→WA, WA→TG, TG→WA).
- Dedektörler: DeepfakeBench Xception ve EfficientNet-B4; ayrıca Xception'a kısa ek eğitim.
- Güven aralıkları: kişi / video çifti bazında eşleştirilmiş bootstrap.

## Başlıca sonuçlar (300 görsel, AUC)
| Model | Orijinal | WhatsApp | Telegram |
|---|---|---|---|
| Xception (hazır) | 0,928 | 0,921 | 0,910 |
| EfficientNet-B4 (hazır) | 0,918 | 0,914 | 0,914 |
| Xception, sıkıştırmalı ek eğitim | 0,944 | 0,948 | 0,937 |

- Tek paylaşımın etkisi küçük; ikinci paylaşım görseli neredeyse değiştirmedi.
- Hazır modelde yanlış alarmın büyük kısmı karar eşiği ayarıyla giderilebiliyor.
- Sıkıştırmalı eğitimin, aynı eğitimi temiz karelerle alan kontrole göre katkısı çok küçük.
- Üç modelin oy birliği aranırsa görsellerin yaklaşık %85'inde karar veriliyor, bunların yaklaşık %90'ı doğru.

## Sınırlılıklar
- Celeb-DF'te (eğitimde görülmeyen yöntem) oy birliği kuralı sahtelerin yaklaşık yarısını "gerçek" tarafında bırakıyor.
- Ek eğitim yalnızca Deepfakes yöntemiyle yapıldı; diğer FF++ yöntemlerinde ölçülmedi.
- Oy birliği kuralı Celeb-DF sonuçları görüldükten sonra seçildi; eşikler yalnızca doğrulama bölümünden.
- Yalnızca iki platform, masaüstü uygulamaları ve tek hesapla ölçüldü.

## Kurulum
Depoda veri setleri, görseller ve model ağırlıkları **yoktur** (lisans ve boyut).

1. Python 3.12; `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124`
2. [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) kodunu `third_party/DeepfakeBench/` altına koyun.
3. `models/` altına: [DeepfakeBench ağırlıkları](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1)
   (`xception_best.pth`, `effnb4_best.pth`), dlib `shape_predictor_81_face_landmarks.dat`,
   FF++ `splits/test.json` (`ffpp_test.json` adıyla).
4. FaceForensics++ ve Celeb-DF v2 için sahiplerinden erişim izni alın.
5. Ek eğitim: `src/download_ffpp_train.py`, `src/prepare_train.py`, `src/train.py`.
6. Arayüz: `UYGULAMA.bat` (ek eğitimli model ve `pilot/whatsapp`, `pilot/telegram` örnekleri gerekir).
