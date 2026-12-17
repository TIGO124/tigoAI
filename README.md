# TigoAI

TigoAI, sıfırdan eğitilmiş küçük bir Türkçe dil modeli. Ağırlıklar hazır bir modelden alınmadı. Tokenizer dahil her şey açık Türkçe veriyle, tek bir ev ekran kartında (RTX 3060, 12 GB) eğitildi.

Amaç büyük modellerle yarışmak değil. Hedef, Türkçeyi düzgün yazan, haddini bilen ve her gece biraz büyüyen bir küçük model.

## Öne çıkan özellik: Türkçe karakter onarıcı

Onarıcı, Türkçe harfler kullanılmadan yazılmış metne ı, ş, ğ, ç, ö ve ü harflerini geri koyar:

```
python -m tigoai.restore duzelt "bugun hava cok guzel"
```

Ek eğitim gerektirmez. Aday kelimeler, eğitim verisinden çıkarılan sözlükten gelir. Sözlükte olmayan bir kelimenin bütün aksanlı biçimleri denenir. Ön eğitimli model de adayları bağlama göre puanlar. Kullanıcının doğru yazdığı Türkçe harflere dokunulmaz.

Ölçüm, eğitimde kullanılmayan 60 FineWeb paragrafında (3.162 kelime), 2 CPU çekirdeğiyle yapıldı. Tablodaki sayılar doğru çıkan kelimelerin oranı:

| Yöntem | Yalnız Türkçe harfler silinmiş | Karışık bozma |
|---|---|---|
| Metne dokunmamak | %57,1 | %63,3 |
| Yalnız sözlük | %96,9 | %89,1 |
| Onarıcı | %98,5 | %90,0 |
| Sohbet modeli ("Düzelt:" görevi) | %77,1 | %77,5 |

Karışık bozmada Türkçe harflerin yanı sıra küçük harf, yazım ve noktalama hataları da var. Onarıcının bu testte kalan hataları çoğunlukla boşluk ve yazım hataları, örneğin "hiç bir" ve "Çünki". Sohbet modeli uzun metinde döngüye girip metni yeniden yazdığı için `/duzelt` komutu onarıcıyı kullanır.

4 GB RAM'li bir sunucu için küçük `mini` modeli yeterli; doğruluğu `orta`dan yalnız 0,2 puan düşük. 2 CPU çekirdeğinde 17 kelimelik bir cümle yaklaşık 0,3 saniyede düzelir ve en fazla yaklaşık 0,94 GB RAM kullanılır.

## Model

- Yalnız çözücüden (decoder-only) oluşan bir GPT. RoPE, RMSNorm, SwiGLU ve QK-norm kullanır; giriş ve çıkış katmanları aynı ağırlıkları paylaşır.
- Tokenizer bayt düzeyinde BPE, 32.768 parçalık.
- Ön ayarlar `config/presets.json` dosyasında. `mini` 26,7 milyon parametre (8 katman, 384 boyut), `orta` 110,1 milyon parametre (12 katman, 768 boyut). İkisinin bağlamı 1.024 token.
- Optimizer Muon. Gece kuyruğu önce Muon ile AdamW'yi kısa bir denemede karşılaştırıyor ve kazananla devam ediyor; kazanan Muon oldu. Öğrenme oranı WSD takvimiyle değişir, eğitim `torch.compile` ile hızlandırılır.
- `orta`, 6,00 milyar token ön eğitimden sonra doğrulama kaybında 3,1737'ye (bayt başına 0,9072 bit) indi.
- Sohbet modeli `orta-sohbet`, `orta` üzerine açık Türkçe sohbet setleriyle ince ayar yapılarak eğitildi; kayıp yalnız asistanın tokenlarında hesaplanır. Akıcı konuşuyor ama bilgi hataları sık.

## Kurulum (Windows)

`Kur.bat`, Python 3.12 ile sanal ortamı kurar ve PyTorch 2.14.1 (CUDA 13.0) ile triton-windows'u yükler.

## Kullanım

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
python -m tigoai.restore olc --sohbet orta-sohbet --bozma karisik    # onarıcıyı sohbet modeliyle karşılaştır
python -m pytest                                # testler
```

## Veri

Ön eğitim verisi FineWeb2-HQ'nun Türkçe bölümü (ODC-By 1.0) ve Türkçe Vikipedi (finewiki, CC BY-SA 4.0). Sohbet ince ayarı, Apache-2.0 ve MIT lisanslı açık Türkçe setlerden kurulur. `python -m tigoai.sft_data` çalışınca kaynakların tam listesi ve her kaynaktan kullanılan satır sayısı `data/LISANSLAR.md` dosyasına yazılır.

Sohbet verisi üç şekilde düzenlenir:
- "Düzelt:" görevi eklenir. Vikipedi metni kurallarla bozulur, beklenen cevap özgün metin olur. Onarıcının ölçüldüğü paragraflar bu görevde hiç kullanılmaz.
- Kullanıcı bir şey istemediği halde cevabı kullanıcının mesajının düzeltilmiş kopyası olan satırlar atılır.
- Sohbetlerin %15'inde kullanıcı mesajı özensiz yazılmış hale getirilir, cevap aynı kalır. Böylece model kötü yazılmış soruya da cevap vermeyi öğrenir.

Veri, checkpoint, log ve model dosyaları büyük oldukları için depoda yok (`data/`, `checkpoints/`, `logs/`, `models/`).

## Durum

- `orta` ön eğitimi (6 milyar token) ve ilk sohbet modeli tamamlandı.
- Sohbet verisi düzeltildi. İkinci sohbet modeli, modelin kendini tanıttığı kimlik örnekleri yazılınca eğitilecek.
- Planlananlar: cevabın yanında modelin ne kadar emin olduğunu göstermek, her gece yeni veriyle büyüyen bir eğitim döngüsü ve Vikipedi'ye dayanan cevaplar.
