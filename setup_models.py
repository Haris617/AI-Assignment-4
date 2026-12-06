"""Download the two pretrained ONNX models from the official OpenCV Zoo.

  YuNet  (face detector, ~0.2 MB)   - Wu et al., 2023, Apache-2.0
  SFace  (face embedder, ~37 MB)    - Zhong et al., 2021, Apache-2.0
"""
import urllib.request

import config

URLS = {
    config.YUNET_MODEL: "https://github.com/opencv/opencv_zoo/raw/main/models/"
                        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    config.SFACE_MODEL: "https://github.com/opencv/opencv_zoo/raw/main/models/"
                        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


def main():
    config.MODELS_DIR.mkdir(exist_ok=True)
    for path, url in URLS.items():
        if path.exists() and path.stat().st_size > 100_000:
            print(f"ok      {path.name}")
            continue
        print(f"get     {path.name}")
        urllib.request.urlretrieve(url, path)
        print(f"saved   {path.name} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
