# LearnglishNeo | Hatırlama tahmin deneyleri

## Kaynak

Settles, B. (2017). Replication Data for: A Trainable Spaced Repetition Model for Language Learning [Veri kümesi, Sürüm 1]. Harvard Dataverse. https://doi.org/10.7910/DVN/N8XJME
Dosya settles.acl16.learning_traces.13m.csv.gz (3091087). CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/ . Akademik kullanım için İngilizce alt kümesi seçildi ve tam tekrarlar çıkarıldı. Ham veriler, kullanıcı kimlikleri ve ara veri dosyası pakete dahil edilmedi.

## Yeniden çalıştırma

Python 3.12.16, Linux x86_64, AMD EPYC 9V74, yaklaşık 9,7 GiB bellekli ortam. Hesaplamalar tek BLAS iş parçacığıyla yapıldı. Dosyaları boş bir klasöre çıkarın. Komutları o klasörde sırasıyla çalıştırın. Önceki çıktıları korumak için kopya kullanın.

    python -m pip install -r requirements.txt
    python prepare.py
    python run.py
    python verify.py
    python plot.py

prepare.py özgün dosyayı data.gz olarak indirir ve bütünlüğünü denetler. Gerekirse aynı dosyayı https://dataverse.harvard.edu/api/access/datafile/3091087 adresinden bu adla kaydedin. check_rows.py isteğe bağlı bağımsız satır kontrolüdür ve ilave bellek kullanır. verify.py yalnız kendi çalıştırdığınız run.py ile üretilen yerel model kayıtlarını okumalıdır. Paket hazır pickle dosyası içermez.

## Kararlar ve kayıtlar

audit.json veri özeti ve SHA-256 değerini içerir. Oturum oranı için mutlak tolerans 0,000001 kullanıldı. Tam tekrarlar çıkarıldı. Aynı kullanıcı, kelime ve zaman bilgisine sahip fakat diğer alanları farklı olan 12 ek satır korundu. Kullanıcı kimlikleri sıralanıp NumPy default_rng(42) ile karıştırıldı. İlk yüzde 70 eğitim, sonraki yüzde 15 doğrulama ve son yüzde 15 test için ayrıldı. Kesim noktaları aşağı yuvarlandı. Her satır eşit ağırlıklı. Tahmin anında oturum sonuçları girdi değildir.

Ridge girdileri log1p(gün), log1p(geçmiş doğru), log1p(geçmiş yanlış) ve (doğru+1)/(toplam+2). Ölçekleyici eğitim kümesinde uyarlandı. Çıktı [0,1] aralığına kırpıldı. Sadeleştirilmiş HLR için log2(h) = sabit + b log1p(doğru) + c log1p(yanlış) değeri [-20,20] aralığına kırpıldı. Tahmin 2^(-gün/h). Amaç ortalama kare hata ve sabit dahil L2 cezasının toplamıdır. Yarı ömür hedefi kullanılmadı. Sıfır başlangıç, L-BFGS-B. Ridge0 yalnız süre, HLR0 yalnız sabit yarı ömür ve geçen süre kullanır. Hiperparametre seçimi doğrulama MAE ile yapıldı. Doğrulama kümesi eğitime eklenmedi.

validation.csv tüm adayları, results.csv ortak test sonuçlarını verir. fit_seconds seçilmiş modelin tek eğitim süresi, grid_seconds tüm adayların eğitim süreleri toplamı, predict_seconds testte tek tahmin çağrısının süresidir. Veri okuma ve özellik oluşturma hariçtir. bytes, protokol 5 ile serileştirilen Python nesnesinin boyutudur. Ridge ölçekleyiciyle birlikte, HLR parametre dizisi olarak, ortalama tek sayı olarak saklandı. Bunlar toplam dağıtım boyutu değildir. Tek koşudaki süreler donanıma bağlıdır.

paired.csv ilk model MAE eksi ikinci model MAE ve yüzdelik yöntemiyle %95 güven aralığı verir. 2000 kez aynı test kullanıcıları yerine koyarak yeniden örneklendi. Her çekilen kullanıcının tüm satırları iki modelde birlikte sayıldı. Eğitim tekrarlanmadı. groups.csv süre (gün) ve geçmiş karşılaşma sayısına göre betimsel incelemedir. verification.json bağımsız metrik kontrolü ve ek tanımlayıcı değerleri içerir. Test kümesi model seçimi için kullanılmadı.

Bu deney gözlenen oturum doğru cevap oranını tahmin eder. Uygulamada kalıcılık, öğrenme kazanımı veya en uygun tekrar günü ölçülmedi.

## Ek hata incelemesi

run.py sonrasında python subgroup.py komutu ile subgroup.csv oluşturulur. Gözlenen p_recall değerinin 1 olduğu ve 1 altında kaldığı test kayıtları karşılaştırılmıştır. Gruplar yalnızca test sonrasında betimsel inceleme amacıyla kullanılmıştır. Model seçimi veya eğitim tekrarlanmamıştır.