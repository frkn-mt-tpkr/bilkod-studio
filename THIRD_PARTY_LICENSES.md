# Üçüncü Taraf Lisansları

Bu deponun kendi kodu MIT lisanslıdır (bkz. [LICENSE](LICENSE)). Aşağıdaki bileşenler kendi lisanslarıyla gelir.

## Modeller

| Bileşen | Lisans | Lisans metni |
|---|---|---|
| 4xRealWebPhoto v4 DAT-2 (`backend/models/4xRealWebPhoto_v4_dat2.onnx`, depoda). Resmi dosya `4xRealWebPhoto_v4_fp32_opset17.onnx`; yalnızca adı değiştirildi, içeriği aynı (SHA-256 `a9a3a909…596589e`). | **CC BY 4.0**, © Philip Hofmann (Phhofm), https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2. Model "olduğu gibi", hiçbir garanti olmadan sunulur. | [licenses/4xRealWebPhoto_v4_dat2_CC-BY-4.0.txt](licenses/4xRealWebPhoto_v4_dat2_CC-BY-4.0.txt), https://creativecommons.org/licenses/by/4.0/ |
| DAT mimarisi ve DAT_2_x4 ön eğitimi | Apache-2.0, https://github.com/zhengchen1999/DAT | [licenses/DAT_LICENSE.txt](licenses/DAT_LICENSE.txt) |
| RestoreFormer++ (kod ve ağırlıklar). Ağırlıklar depoda yok; kullanıcının bilgisayarında resmi sürümden indirilip ONNX'e çevrilir. `backend/tools/restoreformer_arch.py` resmi koddan alınmıştır, yalnızca başlık eklendi. | Apache-2.0, https://github.com/wzhouxiff/RestoreFormerPlusPlus | [licenses/RestoreFormerPlusPlus_LICENSE.txt](licenses/RestoreFormerPlusPlus_LICENSE.txt) |
| FFHQ veri seti (RestoreFormer++ bununla eğitilmiştir; veri seti depoda yok) | CC BY-NC-SA 4.0, NVIDIA, https://github.com/NVlabs/ffhq-dataset | https://creativecommons.org/licenses/by-nc-sa/4.0/ |
| YuNet (`backend/models/face_detection_yunet_2023mar.onnx`, depoda, resmi dosyayla aynı) | MIT, © 2020 Shiqi Yu, https://github.com/opencv/opencv_zoo | [licenses/YuNet_OpenCV-Zoo_LICENSE.txt](licenses/YuNet_OpenCV-Zoo_LICENSE.txt) |
| facexlib: `backend/app/face_restore.py` içindeki 5 noktalı FFHQ yüz hizalama şablonu (`FFHQ_TEMPLATE_512`) buradan alınmıştır | MIT, © 2020 Xintao Wang, https://github.com/xinntao/facexlib | [licenses/facexlib_LICENSE.txt](licenses/facexlib_LICENSE.txt) |

## Kurulumda indirilen paketler (depoda yok)

| Paket | Lisans |
|---|---|
| onnxruntime, onnxruntime-directml, onnxruntime-gpu | MIT (DirectML.dll: Microsoft DirectML lisansı) |
| NVIDIA CUDA / cuDNN paketleri (yalnızca Linux + NVIDIA) | NVIDIA yazılım lisansı, PyPI'dan kullanıcıya kurulur |
| PyTorch (CPU, yüz modelini bir kez çevirmek için) | BSD-3-Clause |
| FastAPI, Pydantic | MIT |
| Uvicorn, Starlette, NumPy | BSD-3-Clause |
| python-multipart, OpenCV (opencv-python-headless) | Apache-2.0 |
| Pillow | MIT-CMU |
| OpenCV hazır paketi | Apache-2.0 (içindeki FFmpeg: LGPL-2.1) |
| pillow-heif | Kaynak BSD-3-Clause; hazır paketler içindeki libheif / libde265 (LGPL-3) ve x265 (GPL-2) nedeniyle GPL-2 |
| React, React DOM, heic2any, smartcrop, Vite, Tailwind CSS, PostCSS, Autoprefixer | MIT (heic2any içinde libheif, LGPL-3) |
| JSZip | MIT veya GPL-3.0 (MIT seçildi) |
| lucide-react (ikonlar) | ISC |
| TypeScript | Apache-2.0 |
| Diğer alt bağımlılıklar (anyio, h11, httptools, websockets, watchfiles, PyYAML, protobuf, flatbuffers, pako, readable-stream vb.) | MIT, BSD, Apache-2.0, ISC, PSF-2.0, Zlib; certifi MPL-2.0 |
| Geliştirme araçları (esbuild, Rollup vb.; yalnızca derlemede) | MIT, ISC, Apache-2.0, BSD; caniuse-lite CC BY 4.0 |

Uygulama hazır bir yazı tipi içermez; yazı tipleri kullanıcının kendi yüklediği dosyalardır.
