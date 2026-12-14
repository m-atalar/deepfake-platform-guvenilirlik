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
| Xception, ek eğitim (kontrol, temiz kareler) | 0,940 | 0,934 | 0,925 |
| Xception, sıkıştırmalı ek eğitim | **0,950** | **0,949** | **0,940** |

- Tek paylaşımın etkisi küçük; ikinci paylaşım görseli neredeyse değiştirmedi.
- Hazır modelde yanlış alarmın büyük kısmı karar eşiği ayarıyla giderilebiliyor.
- Sıkıştırmalı eğitim, hazır modele ve aynı ayarlı kontrole göre Celeb-DF'te de daha iyi
  (kare AUC: hazır 0,735; kontrol 0,728; sıkıştırmalı 0,767). Kazanç orijinal görsellerde de var,
  yani yalnızca platform sıkıştırmasına özgü değil.
- Üç modelin oy birliği aranırsa 300'lük sette görsellerin %83-85'inde karar veriliyor, bunların
  %88-91'i doğru; gerçek görsele "sahte" deme oranı %2-3.

### Tek yöntemle ek eğitim yanıltıcı olabiliyor
İlk ek eğitim yalnızca Deepfakes sahteleriyle yapılmıştı. 300'lük sette iyi görünmesine rağmen
diğer yöntemlerde hazır modelden kötüydü. Eğitim dört FF++ yöntemiyle tekrarlandı:

| AUC (FF++ test, c23) | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| Xception (hazır) | 0,984 | 0,987 | 0,979 | 0,942 |
| Ek eğitim, yalnız Deepfakes | 0,996 | 0,969 | 0,945 | 0,921 |
| Ek eğitim, dört yöntem | 0,986 | 0,987 | 0,988 | 0,957 |

## Grafikler
![AUC](results/grafikler/1_auc.png)
![Kararlar](results/grafikler/2_kararlar.png)
![Yöntemler](results/grafikler/3_yontemler.png)
![Paylaşım sayısı](results/grafikler/4_paylasim_sayisi.png)

## Sınırlılıklar
- Celeb-DF'te (eğitimde görülmeyen yöntem) oy birliği kuralı sahtelerin yalnızca %21'ini yakalıyor,
  %41'i "gerçek" tarafında kalıyor, gerisi "emin değilim".
- Dört yöntemle yeniden eğitme ve oy birliği kuralı, test sonuçları görüldükten sonra kararlaştırıldı;
  test setleri tamamen "görülmemiş" değil. Model seçimi ve eşikler yalnızca doğrulama bölümünden.
- Celeb-DF güven aralıkları video bazında bootstrap'tır; videolar arasında ortak kişiler olduğu için
  iyimser olabilir.
- Yalnızca iki platform, masaüstü uygulamaları ve tek hesapla ölçüldü.

## Kurulum
Depoda veri setleri, görseller ve model ağırlıkları **yoktur** (lisans ve boyut).

1. Python 3.12; `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124`
2. [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) kodunu `third_party/DeepfakeBench/` altına koyun.
3. `models/` altına: [DeepfakeBench ağırlıkları](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1)
   (`xception_best.pth`, `effnb4_best.pth`), dlib `shape_predictor_81_face_landmarks.dat`,
   FF++ `splits/test.json` (`ffpp_test.json` adıyla).
4. FaceForensics++ ve Celeb-DF v2 için sahiplerinden erişim izni alın.
5. Ek eğitim: `src/download_ffpp_train.py`, `src/prepare_train.py`, `src/train.py 4yontem`.
6. Arayüz: `UYGULAMA.bat` (ek eğitimli model ve `pilot/whatsapp`, `pilot/telegram` örnekleri gerekir).
