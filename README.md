# Bilkod Studio

**Bilgisayarında, internete fotoğraf göndermeden çalışan sosyal medya görsel stüdyosu.**

Bilkod Studio, **Bilkod topluluğu** için geliştirilmiş, tamamen yerel çalışan açık kaynaklı bir fotoğraf aracıdır.
Fotoğrafların bilgisayarından hiç çıkmaz: yapay zekâ modelleri senin işlemcinde çalışır.

## Neler yapabilir?

| Modül | Ne işe yarar |
|---|---|
| **1. Akıllı Kırpma** | 1:1, 4:5, 3:4, 4:3, 9:16 ve özel boyutlar. Yüzü ve konuyu otomatik ortalar, tekli veya toplu (`.zip`) dışa aktarır. |
| **2. Kalite Artırma (AI)** | DAT-2 ile 1x / 2x / 4x netleştirme, RestoreFormer++ ile yüz belirginleştirme. Ekran kartı varsa onu, yoksa işlemciyi kullanır. |
| **3. Post Editörü** | Parlaklık, kontrast, doygunluk, sıcaklık, vinyet. Sürüklenebilir metin katmanları ve kendi `.ttf` / `.otf` fontların. |
| **4. Story Stüdyosu** | 1080×1920 hazır Story ve soru şablonları, Instagram güvenli alan rehberi. |

Diğer özellikler: `.HEIC` / `.HEIF` desteği, çoklu fotoğraf kuyruğu ve tek tıkla başlatma.

## Kurulum ve çalıştırma (3 adım)

**1. Bunları bir kez kur** (bilgisayarında yoksa):
- [Python 3.11 veya üstü](https://www.python.org/downloads/). Kurulumda **"Add python.exe to PATH"** kutusunu işaretle.
- [Node.js LTS](https://nodejs.org/) (18 veya üstü)

**2. Depoyu indir.** İkisinden biri yeterli:
- GitHub sayfasında **Code → Download ZIP**'e bas ve ZIP'i bir klasöre çıkar, ya da
- `git clone https://github.com/frkn-mt-tpkr/bilkod-studio.git`

**3. Başlat.** Tarayıcıda stüdyo açılır: `http://localhost:5173`
- **Windows:** `Bilkod Studio (Windows).bat` dosyasına çift tıkla.
- **macOS:** Terminal'de proje klasörüne gir ve bir kez `chmod +x "Bilkod Studio (Mac).command"` yaz. Sonra `Bilkod Studio (Mac).command` dosyasına çift tıkla. İlk açılışta "tanımlanamayan geliştirici" uyarısı çıkarsa dosyaya sağ tıklayıp **Aç**'ı seç.
- **Linux:** Terminal'de proje klasörüne gir, bir kez `chmod +x "Bilkod Studio (Linux).sh"` yaz, sonra `./"Bilkod Studio (Linux).sh"` ile başlat. Ubuntu/Debian'da Python sanal ortamı için gerekirse önce `sudo apt install python3-venv` kur.

Başka hiçbir dosyayı elle indirmen ya da bir yere koyman gerekmez. İlk açılışta başlatıcı gerekenleri kendisi kurar. Bu birkaç dakika sürebilir ve yalnızca bir kez olur:
- Python paketleri ve arayüz paketleri kurulur, arayüz derlenir.
- Netleştirme (DAT-2, 49 MB) ve yüz bulucu modelleri zaten depoda gelir.
- Yüz modeli depoda yoktur. **Yüz içeren ilk fotoğrafta uygulama onu RestoreFormer++'ın resmi GitHub sayfasından indirir** ve bilgisayarında bir kez hazırlar (geçici olarak PyTorch kurulur, iş bitince silinir). Bu ilk seferde 5-10 dakika sürebilir.

Sonraki açılışlar birkaç saniye sürer. **Kapatmak için tarayıcıdaki stüdyo sekmesini kapatman yeterli**, uygulama yaklaşık 20 saniye içinde kendiliğinden kapanır. Sayfayı yenilemek uygulamayı kapatmaz.

> En az 8 GB RAM önerilir. Windows'ta DirectX 12 destekli ekran kartı, Apple çipli Mac'lerde (M1 ve sonrası) Core ML, Linux'ta NVIDIA kartlarda CUDA kullanılır (başlatıcı NVIDIA kartı görünce GPU paketini ilk seferde kendisi kurar; CUDA kütüphaneleri eksikse işlemciyle devam eder), yoksa işlemci. İşlemcide büyük fotoğraflar onlarca dakika sürebilir. Bellek yetmezse işlem atlanmaz, bekleyip devam eder.

## Kalite Artırma nasıl kullanılır?

1. **Kalite Artırma** modülünü aç ve fotoğrafları sürükle.
2. Fotoğraf yüklenince **otomatik ayar** onu ölçer (bulanıklık, gürültü, boyut, yüz) ve ölçeği (1x / 2x / 4x) ile aşağıdaki iki ayarı kendisi seçer. İstersen elle değiştirebilir, **Otomatik ayarla** ile geri dönebilirsin:
   - **Netlik gücü:** 0 düz büyütme, 80 yapay zekâ netliği, 100 ekstra keskin.
   - **Yüz belirginleştirme:** 0 kapalı, yükseldikçe daha belirgin.
   - **Ekstra AI** (isteğe bağlı): saç, kaş ve kirpik gibi detayları daha da güçlendirir. Biraz daha uzun sürer.
3. **Netleştir**'e bas, önce/sonra çizgisiyle karşılaştır, indir.

Her fotoğrafın ayarı kendine aittir. "Tüm fotoğraflara uygula" açıksa değişiklik hepsine gider.

## Lisans

Kod [MIT](LICENSE) lisanslıdır. Modellerin lisansları [`licenses/`](licenses/) klasöründe ve [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) dosyasındadır.
