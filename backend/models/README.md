# ONNX Modelleri Dizini

Depoda yerleşik gelen modeller:
- `realesr-general-x4v3.onnx` — Real-ESRGAN v3 genel süper çözünürlük (1x / 2x / 4x)
- `face_detection_yunet_2023mar.onnx` — OpenCV YuNet yüz algılayıcı

## Yüz onarımı (isteğe bağlı, yalnızca araştırma ve değerlendirme amaçlı)
- `gfpgan_1.4.onnx` depoda yoktur. Yüz içeren ilk fotoğrafta uygulama resmi `GFPGANv1.4.pth` dosyasını
  https://github.com/TencentARC/GFPGAN/releases/tag/v1.3.4 adresinden indirir, `backend/tools/gfpgan_export.py`
  ile bilgisayarda ONNX'e çevirir, sonra `.pth` dosyasını ve geçici PyTorch ortamını siler.
- Lisans: `licenses/GFPGAN_LICENSE.txt`.
