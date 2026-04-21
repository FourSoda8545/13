"""Seguimiento de rostro y mano con interpretación por punto y línea."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import cv2
import mediapipe as mp

from .gestureVoiceRaven import (
    GestureActionEngine,
    HandSnapshot,
    RavenClient,
    VoiceCommandEngine,
    classifyHandGesture,
)
from .visionCore import BiasController, MotionFlow, centroid, estimateBrightness, estimateRelativeDepth


@dataclass
class RuntimeConfig:
    camera: int = 0
    minDetection: float = 0.55
    minTracking: float = 0.55
    showMesh: bool = False
    enableVoice: bool = False
    ravenUrl: str = "http://localhost:8000/raven"


def drawHandPointsAndLines(frame, handLandmarks, widthPx: int, heightPx: int) -> None:
    """Dibuja interpretación de mano por punto y línea."""
    mpHands = mp.solutions.hands

    pointList = []
    for landmark in handLandmarks.landmark:
        xValue = int(landmark.x * widthPx)
        yValue = int(landmark.y * heightPx)
        pointList.append((xValue, yValue))
        cv2.circle(frame, (xValue, yValue), 3, (0, 200, 255), -1)

    for startIndex, endIndex in mpHands.HAND_CONNECTIONS:
        firstPoint = pointList[startIndex]
        secondPoint = pointList[endIndex]
        cv2.line(frame, firstPoint, secondPoint, (155, 230, 0), 2)


def handSnapshotFromLandmarks(handednessLabel: str, handLandmarks) -> HandSnapshot:
    pointList = [(landmark.x, landmark.y, landmark.z) for landmark in handLandmarks.landmark]
    return HandSnapshot(handedness=handednessLabel, landmarks=pointList)


def buildParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Seguidor de rostro y mano con OpenCV2")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--minDetection", type=float, default=0.55)
    parser.add_argument("--minTracking", type=float, default=0.55)
    parser.add_argument("--showMesh", action="store_true")
    parser.add_argument("--enableVoice", action="store_true")
    parser.add_argument("--ravenUrl", type=str, default="http://localhost:8000/raven")
    return parser


def main() -> None:
    args = buildParser().parse_args()
    config = RuntimeConfig(
        camera=args.camera,
        minDetection=args.minDetection,
        minTracking=args.minTracking,
        showMesh=args.showMesh,
        enableVoice=args.enableVoice,
        ravenUrl=args.ravenUrl,
    )

    mpFace = mp.solutions.face_detection
    mpHands = mp.solutions.hands
    mpDraw = mp.solutions.drawing_utils

    capture = cv2.VideoCapture(config.camera)
    if not capture.isOpened():
        raise RuntimeError(f"No se pudo abrir cámara índice {config.camera}")

    biasController = BiasController(config.minDetection, config.minTracking)
    motionFlow = MotionFlow(alpha=0.25)
    ravenClient = RavenClient(baseUrl=config.ravenUrl)
    voiceEngine = VoiceCommandEngine()

    statusMessage = "listo"

    def onAction(actionName: str) -> None:
        nonlocal statusMessage
        okSend, responseText = ravenClient.sendAction(actionName, payload={"source": "gestureVoice"})
        if okSend:
            statusMessage = f"Raven ok: {actionName}"
        else:
            statusMessage = f"{actionName} local ({responseText[:60]})"

    actionEngine = GestureActionEngine(onAction=onAction)

    with mpFace.FaceDetection(
        model_selection=0,
        min_detection_confidence=config.minDetection,
    ) as faceDetector, mpHands.Hands(
        max_num_hands=2,
        min_detection_confidence=config.minDetection,
        min_tracking_confidence=config.minTracking,
    ) as handDetector:
        while True:
            okFrame, frame = capture.read()
            if not okFrame:
                break

            heightPx, widthPx, _ = frame.shape
            rgbFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            grayFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            brightness = estimateBrightness(grayFrame)
            faceResult = faceDetector.process(rgbFrame)
            handResult = handDetector.process(rgbFrame)

            faceDepth = 0.0
            if faceResult.detections:
                detection = faceResult.detections[0]
                boundBox = detection.location_data.relative_bounding_box

                xValue = int(max(0, boundBox.xmin) * widthPx)
                yValue = int(max(0, boundBox.ymin) * heightPx)
                boxWidth = int(boundBox.width * widthPx)
                boxHeight = int(boundBox.height * heightPx)

                faceDepth = estimateRelativeDepth(boxWidth, widthPx)
                centerX, centerY = motionFlow.update((xValue + boxWidth * 0.6, yValue + boxHeight * 0.5))

                cv2.rectangle(frame, (xValue, yValue), (xValue + boxWidth, yValue + boxHeight), (200, 220, 40), 2)
                cv2.circle(frame, (int(centerX), int(centerY)), 4, (0, 120, 140), -1)

                if config.showMesh:
                    mpDraw.draw_detection(frame, detection)

            dynDetect, dynTrack = biasController.dynamicThresholds(brightness=brightness, depth=faceDepth)

            gestureByHand: dict[str, str] = {}
            if handResult.multi_hand_landmarks:
                handLabels = handResult.multi_handedness or []
                for handIndex, handLandmarks in enumerate(handResult.multi_hand_landmarks):
                    drawHandPointsAndLines(frame, handLandmarks, widthPx, heightPx)

                    handPoints = [(landmark.x * widthPx, landmark.y * heightPx) for landmark in handLandmarks.landmark]
                    handCenterX, handCenterY = centroid(handPoints)
                    cv2.circle(frame, (int(handCenterX), int(handCenterY)), 5, (255, 0, 255), -1)

                    handednessLabel = "Unknown"
                    if handIndex < len(handLabels):
                        handednessLabel = handLabels[handIndex].classification[0].label

                    snapshot = handSnapshotFromLandmarks(handednessLabel, handLandmarks)
                    gestureName = classifyHandGesture(snapshot)
                    gestureByHand[handednessLabel] = gestureName
                    cv2.putText(
                        frame,
                        f"{handednessLabel}: {gestureName}",
                        (int(handCenterX) - 30, int(handCenterY) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        2,
                    )

            actionName = actionEngine.evaluate(gestureByHand)
            if actionName:
                statusMessage = f"Accion por gesto: {actionName}"

            cv2.putText(frame, f"Luz: {brightness:.2f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
            cv2.putText(frame, f"Profundidad: {faceDepth:.2f}", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
            cv2.putText(frame, f"Sesgo detect track: {dynDetect:.2f}/{dynTrack:.2f}", (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 220, 255), 2)
            cv2.putText(frame, f"Estado: {statusMessage}", (12, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 2)
            cv2.putText(frame, "q: salir | v: voz", (12, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 2)

            cv2.imshow("Face Hand Tracker", frame)
            keyCode = cv2.waitKey(1) & 0xFF
            if keyCode == ord("q"):
                break
            if keyCode == ord("v") and config.enableVoice:
                voiceText = voiceEngine.listenOnce(languageCode="es-ES")
                if voiceText:
                    voiceAction = voiceEngine.parseCommand(voiceText)
                    if voiceAction:
                        onAction(voiceAction)
                        statusMessage = f"Voz: {voiceText} -> {voiceAction}"
                    else:
                        statusMessage = f"Voz sin match: {voiceText}"
                else:
                    statusMessage = "Voz no disponible o no entendida"

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()