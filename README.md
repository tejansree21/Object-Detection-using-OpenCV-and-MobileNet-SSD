# 🧠 Object Detection using Python and OpenCV

## 📘 Overview
This project performs **real-time object detection** using a **pre-trained MobileNet SSD model** integrated with **OpenCV’s Deep Neural Network (DNN)** module.

It can detect multiple objects such as people, cars, dogs, and more from your webcam or video input.

---
You’ll need these pre-trained model files (downloadable from OpenCV’s GitHub):

MobileNetSSD_deploy.prototxt.txt

MobileNetSSD_deploy.caffemodel

Save both in the same folder as your Python script.

## 🎯 Features
- Real-time object detection from webcam or video
- Pre-trained **MobileNet SSD** model (efficient and lightweight)
- Detects 20+ common object classes
- Displays bounding boxes and confidence scores

---

## 🏗️ Model Information
The MobileNet SSD model is trained on the **COCO dataset** and can detect the following classes:
`person, car, bus, dog, cat, chair, bottle, airplane, train, tvmonitor, and more.`

---

## ⚙️ How It Works
1. Capture frames from webcam or video  
2. Resize and normalize the image into a 300×300 blob  
3. Pass the blob into the **MobileNet SSD** model  
4. Draw bounding boxes and display class labels with confidence percentages  

---

## 🚀 How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/object-detection-python.git
   cd object-detection-python
