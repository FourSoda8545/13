from src.gestureVoiceRaven import (
    GestureActionEngine,
    GestureCatalog,
    HandSnapshot,
    VoiceCommandEngine,
    classifyHandGesture,
)


def makeLandmarks(indexUp: bool, middleUp: bool, ringUp: bool, pinkyUp: bool, pinch: bool = False):
    points = [(0.5, 0.8, 0.0)] * 21

    points[6] = (0.45, 0.55, 0.0)
    points[8] = (0.45, 0.45 if indexUp else 0.65, 0.0)

    points[10] = (0.50, 0.55, 0.0)
    points[12] = (0.50, 0.45 if middleUp else 0.65, 0.0)

    points[14] = (0.55, 0.55, 0.0)
    points[16] = (0.55, 0.45 if ringUp else 0.65, 0.0)

    points[18] = (0.60, 0.55, 0.0)
    points[20] = (0.60, 0.45 if pinkyUp else 0.65, 0.0)

    points[4] = (0.30, 0.50, 0.0)
    if pinch:
        points[4] = (0.46, points[8][1], 0.0)

    return points


def testClassifyOpenPalm():
    snapshot = HandSnapshot("Right", makeLandmarks(True, True, True, True))
    assert classifyHandGesture(snapshot) == GestureCatalog.openPalm


def testClassifyFist():
    snapshot = HandSnapshot("Left", makeLandmarks(False, False, False, False))
    assert classifyHandGesture(snapshot) == GestureCatalog.fist


def testClassifyPoint():
    snapshot = HandSnapshot("Right", makeLandmarks(True, False, False, False))
    assert classifyHandGesture(snapshot) == GestureCatalog.point


def testClassifyPinch():
    snapshot = HandSnapshot("Right", makeLandmarks(False, False, False, False, pinch=True))
    assert classifyHandGesture(snapshot) == GestureCatalog.pinch


def testActionEngineMapping():
    emittedValues = []
    engine = GestureActionEngine(onAction=lambda value: emittedValues.append(value), debounceSeconds=0.0)
    engine.evaluate({"Left": GestureCatalog.openPalm, "Right": GestureCatalog.openPalm})
    engine.evaluate({"Right": GestureCatalog.point})
    assert emittedValues == ["pauseFlow", "nextStep"]
    

def testVoiceParseCommand():
    voiceEngine = VoiceCommandEngine()
    assert voiceEngine.parseCommand("por favor siguiente") == "nextStep"
    assert voiceEngine.parseCommand("raven analiza este flujo") == "ravenAnalyze"
    assert voiceEngine.parseCommand("texto libre") is None