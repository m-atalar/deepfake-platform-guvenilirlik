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

## Büyük ölçekli benzetim testi
FF++ test bölümünün 5.599 karesi, WhatsApp/Telegram ayarlarını **taklit eden** sıkıştırmadan geçirildi (AUC).

| Model | Temiz | WhatsApp benzeri | Telegram benzeri |
|---|---|---|---|
| Xception (hazır) | 0,973 | 0,969 | 0,967 |
| EfficientNet-B4 (hazır) | 0,969 | 0,965 | 0,964 |
| Xception, sıkıştırmalı ek eğitim | 0,980 | 0,978 | 0,976 |

Düşüş küçük (0,002–0,006) ama güven aralıkları sıfırı kapsamıyor.

## Uygulama
`UYGULAMA.bat` tek pencerelik bir inceleme programı açar. Her görsel için ekranda bir rapor verir (istenirse PDF):

- karar, üç modelin skoru ve bu skorun 300 test görselinin dağılımındaki yeri,
- **platform izi:** dosya WhatsApp'tan mı, Telegram'dan mı, ikisinden de mi geçmiş,
- **karar karnesi:** programın aynı platformdan geçmiş 300 test görselinde bu kararı kaç kez verdiği ve kaçında haklı çıktığı,
- yakınlaştırılabilir görsel, incelenen yüz, bölge haritası, ELA; SHA-256, EXIF ve yapay zekâ kaydı.

Görseller bilgisayardan çıkmaz: arayüz yalnız `127.0.0.1` üzerinden ve oturuma özel anahtarla çalışır.
Program PyTorch gerektirmez; modeller ONNX biçiminde OpenCV ile çalışır (PyTorch'a göre en büyük skor farkı 0,0006).

### Platform izi ne kadar doğru?
Altı iz birlikte aranır: JPEG tablosu, renk örneklemesi, kodlama biçimi, renk profili, boyut sınırı, EXIF.

| Dosyalar | Sonuç |
|---|---|
| Platformdan geçmemiş (10 özgün, 200 yeniden sıkıştırılmış) | 210 dosyanın 0'ında yanlış iz |
| WhatsApp → WhatsApp | 100 / 100 WhatsApp |
| Telegram → WhatsApp | 100 / 100 Telegram (WhatsApp dosyayı bayt bayt aynı bıraktı) |
| WhatsApp → Telegram | 87 "ikisi birden", 13 Telegram |

Tek kez paylaşılan 600 görselin hepsi de doğru tanındı, ama iz ölçütleri bu görsellerden çıkarıldığı için bu bağımsız bir
ölçüm değildir. İzler masaüstü uygulamalarına aittir; WhatsApp'ın JPEG tablosu tek başına ayırt edici değildir (standart kalite 92).

### Uygulamanın kendi başarısı
Deneyler yüz hizalamada dlib, uygulama OpenCV YuNet kullanır. Bu yüzden uygulama 300 görselde ayrıca ölçüldü:

| AUC | Orijinal | WhatsApp | Telegram |
|---|---|---|---|
| Xception (hazır) | 0,915 | 0,906 | 0,894 |
| EfficientNet-B4 (hazır) | 0,915 | 0,912 | 0,899 |
| Xception, sıkıştırmalı ek eğitim | 0,947 | 0,940 | 0,930 |

WhatsApp'tan geçmiş görsellerde "iz bulundu" kararı 104 kez verildi, 101'i doğruydu; "iz bulunamadı" 137 kez verildi, 115'i doğruydu.
Bu oranlar yarısı sahte olan bir set içindir. Kaçan 22 sahtenin 19'u eğitimde görülmeyen yöntemden (Celeb-DF).

## Bölge haritası
Uygulama, iz bulan modellerin yüzün neresine baktığını (sınıf etkinleşme haritası) gösterir.

Haritanın ne kadar güvenilir olduğu ayrıca ölçüldü:
- FF++ maskeleri yüzün neredeyse tamamını kapladığı için "harita maskenin içinde mi" ölçüsü ayırt edici değil:
  yüzün ortasına konan sabit bir leke de aynı başarıyı alıyor.
- **Yarım yüz testi:** gerçek karenin yalnız bir yarısına (sol/sağ/üst/alt, rastgele) sahte pikseller yapıştırıldı.
  Harita değiştirilen yarıyı karelerin %54–79'unda gösterdi (şans %50). Yani harita kaba bir ipucu, konum kanıtı değil.
- Sıkıştırma haritayı neredeyse değiştirmiyor (gerçek platform çıktılarında ortanca korelasyon ≥ 0,99).

## Yapay zekâ ile düzenlenmiş görseller

Modeller yüz değiştirme/oynatma sahtelerini arar; üretken yapay zekâ ile düzenlenen görseller kapsam dışıdır.
Tek bir denemede (Gemini ile düzenlenmiş bir yüz fotoğrafı) üç model de "iz yok" dedi ve skorlar aynı
fotoğrafın özgün halinden düşük çıktı. Bu bir ölçüm değil, gözlemdir.

İndirilen dosyada ise Google imzalı bir C2PA içerik kimliği vardı. `src/provenance.py` bu beyanı (ve IPTC
dijital kaynak türünü) okur, arayüz ve rapor bunu model oylarının önünde gösterir. İmza doğrulanmaz. Aynı
görsel WhatsApp'tan geçince kayıt silindi: platform işlemi, görselin kaynağına dair en açık izi de yok ediyor.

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
6. Uygulama: `models/` altına OpenCV Zoo'dan `face_detection_yunet_2023mar.onnx` koyun, `python src/export_onnx.py` ile modelleri
   çevirin, sonra `UYGULAMA.bat`. Yalnız uygulama için `numpy`, `opencv-python-headless`, `pillow` ve Microsoft Edge yeterlidir.
   `src/evaluate_app.py` karar karnesini, `src/sikistirma.py` platform izi ölçütlerini üretir.
