# Model files

Downloaded by scripts/download_models.py. Not committed to git.

| File | Role | License | Size | SHA-256 | Source |
|---|---|---|---|---|---|
| face_detection_yunet_2023mar.onnx | face detector (5 landmarks) | MIT (OpenCV Zoo) | 232589 | 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 | https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx |
| face_recognition_sface_2021dec.onnx | primary face embedder (SFace, 128-d) | Apache-2.0 (OpenCV Zoo) | 38696353 | 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 | https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx |
| glintr100.onnx | fallback face embedder (AuraFace, ResNet100, 512-d) | Apache-2.0 (per model card; training-data terms are the publisher's claim) | 260694151 | a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60 | https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx |

Never use: scrfd_10g_bnkps.onnx, 2d106det.onnx, genderage.onnx, 1k3d68.onnx (InsightFace, non-commercial).
