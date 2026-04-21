"""Núcleo de visión: profundidad, luz, sesgos y flujo de movimiento."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


# ==============================
# SECCIÓN 1: PROFUNDIDAD Y LUZ
# ==============================

def clipValue(value: float, lowValue: float, highValue: float) -> float:
    return max(lowValue, min(highValue, value))


def estimateRelativeDepth(faceWidthPx: float, frameWidthPx: float) -> float:
    """Estima profundidad relativa [0..1] usando ancho de rostro en píxeles.

    Valor más alto => rostro más cercano.
    """
    if frameWidthPx <= 0:
        return 0.0
    rawValue = faceWidthPx / frameWidthPx
    return float(clipValue(rawValue * 4.0, 0.0, 2.0)) # 3.5, 0.0, 1.0


def estimateBrightness(grayFrame) -> float:
    """Retorna brillo promedio normalizado [0..1]."""
    if grayFrame is None:
        return 0.0
    if hasattr(grayFrame, "size") and grayFrame.size == 0:
        return 0.0
    meanValue = float(grayFrame.mean()) if hasattr(grayFrame, "mean") else 0.0
    return float(clipValue(meanValue / 255.0, 0.0, 1.0))


# ==================================
# SECCIÓN 2: MANIPULACIÓN DE SESGOS
# ==================================

@dataclass
class BiasController:
    """Ajusta umbrales de confianza con base en condiciones de escena.

    El objetivo es reducir sesgos operativos por iluminación pobre
    o sujetos muy alejados.
    """

    baseDetection: float = 0.55
    baseTracking: float = 0.55

    def dynamicThresholds(self, brightness: float, depth: float) -> tuple[float, float]:
        """Calcula umbrales dinámicos en [0.35..0.90]."""
        lightComp = (0.5 - brightness) * 0.35
        depthComp = (0.5 - depth) * 0.35

        detectValue = self.baseDetection - lightComp - depthComp
        trackValue = self.baseTracking - (lightComp * 0.8) - (depthComp * 0.6)

        detectValue = float(clipValue(detectValue, 0.35, 0.90))
        trackValue = float(clipValue(trackValue, 0.35, 0.90))
        return detectValue, trackValue


# ===============================
# SECCIÓN 3: FLUJO DE MOVIMIENTO
# ===============================

@dataclass
class MotionFlow:
    """Suaviza trayectorias para estabilizar seguimiento visual."""

    alpha: float = 0.22
    lastPoint: tuple[float, float] | None = None

    def update(self, point: tuple[float, float]) -> tuple[float, float]:
        """Aplica suavizado exponencial al punto entrante."""
        if self.lastPoint is None:
            self.lastPoint = point
            return point

        xValue = self.alpha * point[0] + (1 - self.alpha) * self.lastPoint[0]
        yValue = self.alpha * point[1] + (1 - self.alpha) * self.lastPoint[1]
        self.lastPoint = (xValue, yValue)
        return self.lastPoint


def centroid(points: Iterable[tuple[float, float]]) -> tuple[float, float]:
    """Calcula centroide simple de una nube 2D."""
    pointList = list(points)
    if not pointList:
        return 0.0, 0.0
    xMean = sum(point[0] for point in pointList) / len(pointList)
    yMean = sum(point[1] for point in pointList) / len(pointList)
    return float(xMean), float(yMean)