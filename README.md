# Bilkod Studio

**Bilgisayarında, internete fotoğraf göndermeden çalışan sosyal medya görsel stüdyosu.**

Bilkod Studio, **Bilkod topluluğu** için geliştirilmiş, tamamen yerel çalışan açık kaynaklı bir fotoğraf aracıdır.
Fotoğrafların bilgisayarından hiç çıkmaz: yapay zekâ modelleri senin işlemcinde çalışır.

## Neler yapabilir?

| Modül | Ne işe yarar |
|---|---|
| **1. Akıllı Kırpma** | 1:1, 4:5, 3:4, 4:3, 9:16 ve özel boyutlar. Yüzü ve konuyu otomatik ortalar, tekli veya toplu (`.zip`) dışa aktarır. |
| **2. Kalite Artırma (AI)** | Real-ESRGAN ile 1x / 2x / 4x netleştirme ve büyütme. GFPGAN ile bulanık yüz onarımı, gürültü temizleme, doğallık ayarı ve **Otomatik Ayar (AI analiz)**. |
| **3. Post Editörü** | Parlaklık, kontrast, doygunluk, sıcaklık, vinyet. Sürüklenebilir metin katmanları ve kendi `.ttf` / `.otf` fontların. |
| **4. Story Stüdyosu** | 1080×1920 hazır Story ve soru şablonları, Instagram güvenli alan rehberi. |

Diğer özellikler: `.HEIC` / `.HEIF` desteği, çoklu fotoğraf kuyruğu ve tek tıkla başlatma (`baslat.bat`).

### Otomatik Ayar (mini yapay zekâ)
Kalite Artırma modülündeki **Otomatik Ayar (AI analiz)** butonu fotoğrafı inceler ve ayarları kendisi seçer. İnceledikleri şunlar:
- Yüz var mı, varsa ne kadar büyük
- Fotoğraf ne kadar bulanık
- Ne kadar gürültülü, JPEG sıkıştırma izi var mı
- Parlaklık ve renk canlılığı

Ayarları sonradan değiştirirsen, benzer fotoğraflarda senin tercihini öğrenir. Bu bilgi yalnızca kendi bilgisayarında, `backend/data/` klasöründe tutulur. Netleştirmeden sonra sonuç plastik ya da aşırı keskin görünüyorsa küçük bir uyarı gösterir.

## Kurulum ve çalıştırma (3 adım)

**1. Bunları bir kez kur** (bilgisayarında yoksa):
- [Python 3.11 veya üstü](https://www.python.org/downloads/). Kurulumda **"Add python.exe to PATH"** kutusunu işaretle.
- [Node.js LTS](https://nodejs.org/) (18 veya üstü)

**2. Depoyu indir.** İkisinden biri yeterli:
- GitHub sayfasında **Code → Download ZIP**'e bas ve ZIP'i bir klasöre çıkar, ya da
- `git clone https://github.com/frkn-mt-tpkr/bilkod-studio.git`

**3. `baslat.bat`'a çift tıkla.** Tarayıcıda stüdyo açılır: `http://localhost:5173`

Başka hiçbir dosyayı elle indirmen ya da bir yere koyman gerekmez. İlk açılışta `baslat.bat` gerekenleri kendisi kurar. Bu birkaç dakika sürebilir ve yalnızca bir kez olur:
- Python paketleri ve arayüz paketleri kurulur, arayüz derlenir.
- Real-ESRGAN ve yüz bulucu modelleri zaten depoda gelir.
- GFPGAN yüz onarım modeli depoda yoktur. **Yüz içeren ilk fotoğrafta uygulama onu TencentARC'ın resmi GitHub sayfasından kendisi indirir** ve bilgisayarında bir kez hazırlar (geçici olarak PyTorch kurulur, iş bitince silinir). Bu ilk seferde 5-10 dakika sürebilir, ekranda ne yapıldığı yazar.

Sonraki açılışlar birkaç saniye sürer. Kapatmak için siyah pencereyi kapatman ya da `kapat.bat`'ı çalıştırman yeterli.

> İpucu: En az 8 GB RAM önerilir. Ekran kartı gerekmez, her şey işlemcide çalışır.

## Kalite Artırma nasıl kullanılır?

1. **Kalite Artırma** modülünü aç ve fotoğrafları sürükle. Birden fazla fotoğraf ekleyebilirsin.
2. **Otomatik Ayar (AI analiz)** butonuna bas ya da bir karakter seç: *Doğal Dokunuş*, *Portre & Yüz Koruma* veya *Netlik & Detay*.
3. Gerekirse sürgülerle ince ayar yap:
   - **Doğallık Koruma:** Yüksek değer, fotoğrafın kendi dokusunu korur ve yapay görüntüyü azaltır.
   - **Bulanıklık Azaltma / Netlik:** Kenarların ne kadar keskinleşeceğini belirler.
   - **Gürültü Temizleme:** Düz alanlardaki kumlanmayı yumuşatır.
4. Ölçeği seç (1x / 2x / 4x) ve **Netleştir**'e bas.
5. Önce/Sonra çizgisiyle karşılaştır, sonra indir ya da Post / Story modülüne aktar.

> Real-ESRGAN işlemcide çalışır. 1 MP civarı bir fotoğraf yaklaşık 1 dakika sürer. Bellek yetersizse işlem durmaz, "Bellek bekleniyor" yazıp bekler. İstediğin an **İptal** edebilirsin.

## Geliştirme Süreci (Vibe Coding)

Bu proje baştan sona **vibe coding** yaklaşımıyla geliştirilmiştir. Ürün fikri, deneyim kararları ve gerçek kullanım testleri adım adım yönlendirilmiş; mimari ve kodlama süreci yapay zekâ ajanlarıyla (**Claude** & **Gemini**) iş birliği içinde hayata geçirilmiştir.

## Lisans

Kod [MIT](LICENSE) lisanslıdır. Modellerin lisansları [`licenses/`](licenses/) klasöründedir. GFPGAN yalnızca araştırma ve değerlendirme amaçlı kullanılabilir.
