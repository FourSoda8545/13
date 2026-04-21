from src.visionCore import BiasController, MotionFlow, centroid, estimateBrightness, estimateRelativeDepth


class GrayFrameMock:
    def __init__(self, values):
        self.values = values
        self.size = len(values)

    def mean(self):
        return sum(self.values) / len(self.values) if self.values else 0.0


def testDepthBounds():
    assert 0.0 <= estimateRelativeDepth(100, 1920) <= 1.0
    assert estimateRelativeDepth(0, 1920) == 0.0


def testBrightnessBounds():
    grayFrame = GrayFrameMock([127] * 100)
    brightnessValue = estimateBrightness(grayFrame)
    assert 0.45 < brightnessValue < 0.55


def testDynamicThresholdsBounds():
    controller = BiasController(0.55, 0.55)
    detectValue, trackValue = controller.dynamicThresholds(brightness=0.1, depth=0.1)
    assert 0.35 <= detectValue <= 0.90
    assert 0.35 <= trackValue <= 0.90


def testMotionFlowSmoothing():
    motionFlow = MotionFlow(alpha=0.5)
    assert motionFlow.update((10, 10)) == (10, 10)
    xValue, yValue = motionFlow.update((20, 20))
    assert (xValue, yValue) == (15.0, 15.0)


def testCentroidEmptyAndData():
    assert centroid([]) == (0.0, 0.0)
    assert centroid([(0, 0), (2, 2)]) == (1.0, 1.0)
