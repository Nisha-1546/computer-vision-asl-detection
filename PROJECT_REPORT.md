# Project Report

## Team Details
- Group Leader: Aiman Mumtaz, `F23BDOCS1M01070`
- Group Members: Nisha Qamar, `F23BDOCS1M01052`
- Group Members: Maryam Jabbar, `F23BDOCS1M01072`

## Title
**SignSpeak: Real-Time American Sign Language to Text Translator**

## Abstract
This project presents a real-time American Sign Language (ASL) recognition system that converts hand gestures captured from a webcam into text. The application uses MediaPipe Hands to detect 21 hand landmarks, converts the landmarks into a normalized skeleton image, and classifies the gesture with a convolutional neural network (CNN). A rule-based disambiguation layer then maps the predicted gesture group to the final ASL letter. The result is a desktop application that runs locally, supports live inference, and can optionally provide text-to-speech and word suggestions.

## 1. Introduction
Communication between sign-language users and hearing individuals can be difficult when no interpreter or dedicated assistive tool is available. This project aims to reduce that gap by providing a low-cost, camera-based ASL translator that works on standard hardware.

The system is designed for fingerspelling recognition, where each sign corresponds to a letter from A to Z. Instead of relying on specialized gloves or cloud services, it uses computer vision and machine learning to recognize gestures in real time.

## 2. Problem Statement
Many existing sign-language solutions are expensive, complex, or limited in scope. A practical solution should:
- Work with a standard webcam.
- Run locally without internet access.
- Recognize ASL letters reliably.
- Present the result as readable text for easy communication.

## 3. Objectives
The main objectives of the project are:
- Detect ASL gestures from live webcam frames.
- Recognize fingerspelling from A to Z.
- Convert predictions into on-screen text.
- Support a sentence-building workflow.
- Provide optional speech output and word suggestions.
- Keep the system lightweight enough for everyday use.

## 4. Scope
### In Scope
- ASL alphabet recognition
- Single-user webcam input
- Indoor usage with a reasonably plain background
- Local desktop application

### Out of Scope
- Continuous sentence-level translation
- Multi-user or crowded scenes
- Regional sign language variants
- Full grammar correction for translated sentences

## 5. System Overview
The implemented pipeline works as follows:

1. The webcam captures a frame.
2. MediaPipe detects hand landmarks.
3. The landmarks are rendered into a skeleton image.
4. The CNN predicts one of eight visual hand-shape groups.
5. A rule-based resolver converts the group prediction into a specific ASL letter.
6. The application displays the letter and appends it to the sentence when appropriate.

## 6. Methodology
### 6.1 Hand Landmark Detection
MediaPipe Hands is used to identify 21 landmarks on the hand. These landmarks provide a compact and background-resistant representation of the gesture.

### 6.2 Skeleton Rendering
The detected landmarks are drawn onto a white canvas as a skeleton image. This representation reduces dependency on skin tone, lighting variation, and background clutter.

### 6.3 CNN Classification
The rendered skeleton image is passed to a CNN trained on grouped ASL letters. The model predicts one of 8 gesture groups rather than directly predicting 26 letters.

### 6.4 Rule-Based Disambiguation
Several ASL letters share similar static shapes. To improve final classification, the project uses geometric rules based on landmark positions to map the predicted group to the most likely final letter.

## 7. Data and Training
The dataset is organized into 26 folders, one for each letter from A to Z. Each folder contains skeleton images in `.jpg` format.

The training process:
- Reads all images from `ml/data`.
- Maps each letter to one of 8 visual groups.
- Splits the data into train, validation, and test sets.
- Trains the CNN with augmentation and class balancing.
- Saves the best model as `ml/weights/asl_model.keras`.

## 8. Technology Stack
- Python
- OpenCV
- MediaPipe
- TensorFlow
- NumPy
- Tkinter
- Pillow
- scikit-learn

Optional features:
- `pyttsx3` for speech output
- `pyenchant` for word suggestions

## 9. Implementation
The desktop application is implemented in `app.py`. It:
- Opens the webcam.
- Detects a single hand in each frame.
- Shows both the live camera feed and the skeleton preview.
- Displays the current predicted character.
- Builds a sentence from committed characters.
- Supports optional speech and suggestion features.

The project also includes:
- `ml/predictor.py` for model inference
- `ml/skeleton.py` for skeleton rendering
- `ml/disambiguation.py` for final letter resolution
- `ml/train-updated-v.py` for improved training
- `ml/evaluate.py` for test-set evaluation

## 10. Results
The project is functional as a local real-time ASL alphabet translator. The current implementation demonstrates:
- Webcam-based hand tracking
- Live gesture recognition
- Skeleton-based classification
- Final letter disambiguation

Performance depends on:
- Lighting quality
- Camera angle
- Hand positioning
- Similarity between test gestures and training samples

## 11. Limitations
- The system focuses on alphabet recognition, not full sentence translation.
- Some gestures are visually similar and can be confused.
- Prediction quality drops when lighting is poor or the hand is partially visible.
- Word-level sign translation is not implemented in the current codebase.

## 12. Future Improvements
- Add word-level gesture recognition.
- Improve accuracy with more diverse training data.
- Add temporal modeling for dynamic signs.
- Extend the UI with better sentence editing tools.
- Package the application as an executable for easier distribution.

## 13. Conclusion
This project provides a practical, camera-based ASL alphabet recognition system that converts hand gestures into text in real time. By combining MediaPipe hand landmarks, CNN classification, and rule-based disambiguation, the system offers a lightweight solution for assistive communication. It is a strong foundation for future expansion into more advanced word-level sign-language translation.

## References
- MediaPipe Hands documentation
- TensorFlow documentation
- ASL alphabet skeleton-image dataset used in the project
