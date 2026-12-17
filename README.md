<h1 align="center">TigoAI</h1>

<p align="center">
  <b>Sıfırdan eğitilmiş, Türkçeyi düzgün yazan küçük dil modeli</b>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.14" src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Parametre: 110M" src="https://img.shields.io/badge/parametre-110M-6f42c1">
  <img alt="Ön eğitim: 6B token" src="https://img.shields.io/badge/%C3%B6n%20e%C4%9Fitim-6B%20token-0366d6">
  <img alt="Onarıcı: %98,5" src="https://img.shields.io/badge/onar%C4%B1c%C4%B1-%2598%2C5-2ea44f">
</p>

TigoAI, Türkçe için sıfırdan eğitilmiş bir dil modeli. Tokenizer'dan model ağırlıklarına kadar her şey açık Türkçe veriyle, bir ev bilgisayarında eğitildi. En güçlü yanı, Türkçe harfler kullanılmadan yazılmış metni hızla ve doğru düzeltmesi.

## 🔤 Örnekler

Aşağıdaki çıktılar doğrudan TigoAI'nin onarıcısından alındı:

| Yazılan | TigoAI'nin düzelttiği |
|---|---|
| bugun hava cok guzel | bugün hava çok güzel |
| ogretmenimiz yarin sinav yapacagini soyledi | öğretmenimiz yarın sınav yapacağını söyledi |
| agaclarin dallarinda kuslar otuyordu | ağaçların dallarında kuşlar ötüyordu |
| Turkiye'nin en buyuk sehri Istanbul'dur | Türkiye'nin en büyük şehri İstanbul'dur |
| aksam yemeginde sicak corba ictik | akşam yemeğinde sıcak çorba içtik |

```
python -m tigoai.restore duzelt "bugun hava cok guzel"
```

## ✨ Öne çıkanlar

- **Tamamen sıfırdan:** Hazır bir model kullanılmadı. Tokenizer ve ağırlıklar açık Türkçe veriyle eğitildi.
- **Ev bilgisayarında eğitildi:** 110 milyon parametreli model, tek bir RTX 3060 (12 GB) ile 6 milyar token üzerinde eğitildi.
- **%98,5 doğruluk:** Türkçe harfleri silinmiş metinde, onarıcıdan sonra kelimelerin %98,5'i doğru çıkar. Türkçe harf içeren kelimelerde bu oran %99,1. Bunun için ayrıca eğitim gerekmez.
- **4 GB RAM'li sunucuda rahat çalışır:** `mini` modeliyle 2 işlemci çekirdeğinde 17 kelimelik bir cümle yaklaşık 0,2 saniyede düzelir ve 1 GB'tan az RAM yeter. Büyük `orta` modeli bile 2 GB'tan az RAM ile çalışır.
- **Sohbet arayüzü:** Tarayıcıda ve terminalde sohbet edilir. Terminalde `/duzelt` komutu metni düzeltir.

## 🧩 Onarıcı nasıl çalışır?

1. Aday kelimeler, eğitim verisinden çıkarılan sözlükten gelir. Sözlükte olmayan bir kelimenin bütün aksanlı biçimleri denenir.
2. Dil modeli adayları cümlenin bağlamına göre puanlar ve en uygun olanı seçer.
3. Kullanıcının doğru yazdığı Türkçe harflere dokunulmaz.

## 📊 Sonuçlar

Eğitimde hiç kullanılmamış 60 paragrafta (3.162 kelime) doğru çıkan kelimelerin oranı:

| Yöntem | Türkçe harfler silinmiş | Karışık yazım hataları |
|---|---|---|
| Metne dokunmamak | %57,1 | %63,3 |
| Yalnız sözlük | %96,9 | %89,1 |
| **TigoAI onarıcı** | **%98,5** | **%90,0** |

"Karışık yazım hataları" testinde metinde Türkçe harflerin yanı sıra küçük harf, yazım ve noktalama hataları da var. Büyük/küçük harf ve noktalama sayılmadığında onarıcı bu testte de %95,7'ye çıkar.

## 🧠 Model

- Yalnız çözücüden (decoder-only) oluşan bir GPT: RoPE, RMSNorm, SwiGLU ve QK-norm. Giriş ve çıkış katmanları aynı ağırlıkları paylaşır.
- Bayt düzeyinde BPE tokenizer, 32.768 parça.
- İki boy: `mini` 26,7 milyon, `orta` 110,1 milyon parametre. İkisinin de bağlamı 1.024 token.
- Optimizer Muon. 30 milyon tokenlık karşılaştırmada AdamW'yi açık farkla geçti: doğrulama kaybı 6,13 yerine 5,07. Öğrenme oranı WSD takvimiyle değişir, eğitim `torch.compile` ile hızlanır.
- `orta`, 6 milyar token ön eğitimle doğrulama kaybında 3,1737'ye (bayt başına 0,9072 bit) ulaştı.
- Sohbet modeli `orta-sohbet`, `orta` üzerine açık Türkçe sohbet setleriyle ince ayar yapılarak eğitildi.

## 🚀 Kurulum ve kullanım (Windows)

`Kur.bat`, Python 3.12 ile sanal ortamı kurar ve PyTorch 2.14.1 (CUDA 13.0) ile triton-windows'u yükler.

| Komut | Ne yapar |
|---|---|
| `Sohbet.bat` | Tarayıcıda sohbet arayüzünü açar (yalnız bu bilgisayardan erişilir) |
| `SohbetCMD.bat` | Terminalde sohbet; `/duzelt metin` onarıcıyı çalıştırır |
| `Gece.bat` | Gece iş kuyruğu: sıradaki eğitimi kaldığı yerden sürdürür, verilen saatte kaydedip durur |

Adımları elle çalıştırmak için:

```
python -m tigoai.data_prep hepsi --tokens 6B    # ön eğitim verisini indir, tokenizer'ı eğit, .bin dosyalarını yaz
python -m tigoai.sft_data                       # sohbet verisini kur (data/sft)
python -m tigoai.restore sozluk                 # onarıcının sözlüğünü kur (data/sozluk.tsv)
python -m tigoai.train --preset orta --run orta --tokens 6B
python -m tigoai.sft --base models/orta.pt --run orta-sohbet
python -m tigoai.restore olc                    # onarıcının doğruluğunu ve hızını ölç
python -m pytest                                # testler
```

Veri, checkpoint, log ve model dosyaları büyük oldukları için depoda yer almıyor (`data/`, `checkpoints/`, `logs/`, `models/`).

## 📚 Veri

- **Ön eğitim:** FineWeb2-HQ'nun Türkçe bölümü (ODC-By 1.0) ve Türkçe Vikipedi (finewiki, CC BY-SA 4.0).
- **Sohbet:** Apache-2.0 ve MIT lisanslı açık Türkçe sohbet setleri. `python -m tigoai.sft_data` çalışınca kaynakların tam listesi ve her kaynaktan kullanılan satır sayısı `data/LISANSLAR.md` dosyasına yazılır.
- **"Düzelt:" görevi:** Vikipedi metni kurallarla bozulur, beklenen cevap özgün metin olur. Onarıcının ölçüldüğü paragraflar bu görevde hiç kullanılmaz.
- **Temiz sohbet verisi:** Kullanıcı istemeden yapılan düzeltmeler veriden çıkarılır. Sohbetlerin %15'inde kullanıcı mesajı özensiz yazılmış hale getirilir, böylece model kötü yazılmış sorulara da cevap vermeyi öğrenir.

## 🗺️ Yol haritası

- Kendini tanıtan, daha iyi sohbet eden yeni sohbet modeli
- Cevabın yanında modelin ne kadar emin olduğunu göstermek
- Her gece yeni veriyle büyüyen bir eğitim döngüsü
- Vikipedi'ye dayanan cevaplar
