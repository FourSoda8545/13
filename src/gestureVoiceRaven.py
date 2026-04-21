"""Gestos de mano, comandos de voz e integración con Raven."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable


@dataclass
class HandSnapshot:
    handedness: str
    landmarks: list[tuple[float, float, float]]


class GestureCatalog:
    openPalm = "openPalm"
    fist = "fist"
    point = "point"
    pinch = "pinch"
    unknown = "unknown"


def distance2d(firstPoint: tuple[float, float, float], secondPoint: tuple[float, float, float]) -> float:
    xDelta = firstPoint[0] - secondPoint[0]
    yDelta = firstPoint[1] - secondPoint[1]
    return (xDelta * xDelta + yDelta * yDelta) ** 0.5


def fingerExtended(landmarks: list[tuple[float, float, float]], tipIndex: int, pipIndex: int) -> bool:
    tipPoint = landmarks[tipIndex]
    pipPoint = landmarks[pipIndex]
    return tipPoint[1] < pipPoint[1]


def classifyHandGesture(handSnapshot: HandSnapshot) -> str:
    landmarks = handSnapshot.landmarks
    if len(landmarks) < 21:
        return GestureCatalog.unknown

    indexUp = fingerExtended(landmarks, 8, 6)
    middleUp = fingerExtended(landmarks, 12, 10)
    ringUp = fingerExtended(landmarks, 16, 14)
    pinkyUp = fingerExtended(landmarks, 20, 18)

    openPalm = indexUp and middleUp and ringUp and pinkyUp
    closedFist = not indexUp and not middleUp and not ringUp and not pinkyUp

    indexThumbDistance = distance2d(landmarks[8], landmarks[4])
    isPinch = indexThumbDistance < 0.06

    if openPalm:
        return GestureCatalog.openPalm
    if isPinch:
        return GestureCatalog.pinch
    if closedFist:
        return GestureCatalog.fist
    if indexUp and not middleUp and not ringUp and not pinkyUp:
        return GestureCatalog.point
    return GestureCatalog.unknown


@dataclass
class GestureActionEngine:
    onAction: Callable[[str], None]
    debounceSeconds: float = 0.8
    lastActionName: str = ""
    lastActionTime: float = 0.0

    def emitAction(self, actionName: str) -> None:
        nowValue = time.time()
        if actionName == self.lastActionName and (nowValue - self.lastActionTime) < self.debounceSeconds:
            return
        self.lastActionName = actionName
        self.lastActionTime = nowValue
        self.onAction(actionName)

    def evaluate(self, gestureByHand: dict[str, str]) -> str | None:
        leftGesture = gestureByHand.get("Left", GestureCatalog.unknown)
        rightGesture = gestureByHand.get("Right", GestureCatalog.unknown)

        actionName = None
        if leftGesture == GestureCatalog.openPalm and rightGesture == GestureCatalog.openPalm:
            actionName = "pauseFlow"
        elif leftGesture == GestureCatalog.fist and rightGesture == GestureCatalog.fist:
            actionName = "resumeFlow"
        elif rightGesture == GestureCatalog.point:
            actionName = "nextStep"
        elif leftGesture == GestureCatalog.point:
            actionName = "previousStep"
        elif leftGesture == GestureCatalog.pinch or rightGesture == GestureCatalog.pinch:
            actionName = "confirmAction"

        if actionName:
            self.emitAction(actionName)
        return actionName


class VoiceCommandEngine:
    """Motor opcional de comandos de voz con fallback sin dependencias."""

    def __init__(self) -> None:
        self.recognizer = None
        self.microphone = None
        try:
            import speech_recognition as sr

            self.recognizer = sr.Recognizer()
            self.microphone = sr.Microphone()
        except Exception:
            self.recognizer = None
            self.microphone = None

    def isAvailable(self) -> bool:
        return self.recognizer is not None and self.microphone is not None

    def parseCommand(self, textValue: str) -> str | None:
        loweredValue = textValue.strip().lower()
        mapping = {
            "pausa": "pauseFlow",
            "continuar": "resumeFlow",
            "siguiente": "nextStep",
            "anterior": "previousStep",
            "confirmar": "confirmAction",
            "raven analiza": "ravenAnalyze",
        }
        for phrase, actionName in mapping.items():
            if phrase in loweredValue:
                return actionName
        return None

    def listenOnce(self, languageCode: str = "es-ES") -> str | None:
        if not self.isAvailable():
            return None
        import speech_recognition as sr

        assert self.recognizer is not None
        assert self.microphone is not None

        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.2)
            audioData = self.recognizer.listen(source, timeout=3, phrase_time_limit=4)
        try:
            return self.recognizer.recognize_google(audioData, language=languageCode)
        except sr.UnknownValueError:
            return None
        except sr.RequestError:
            return None


@dataclass
class RavenClient:
    baseUrl: str

    def sendAction(self, actionName: str, payload: dict | None = None) -> tuple[bool, str]:
        bodyPayload = payload or {}
        bodyPayload["actionName"] = actionName
        try:
            import requests

            response = requests.post(
                f"{self.baseUrl.rstrip('/')}/command",
                json=bodyPayload,
                timeout=2.5,
            )
            if response.ok:
                return True, response.text[:200]
            return False, f"HTTP {response.status_code}: {response.text[:200]}"
        except Exception as error:
            return False, f"Raven offline: {error}"